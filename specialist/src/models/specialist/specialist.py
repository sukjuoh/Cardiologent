import io
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PIL.Image
from typing import Tuple, List, Optional, Any, Union
from transformers import LlavaForConditionalGeneration, LlavaProcessor
from src.models.specialist.Pretrain_ts_encoder import PPGTimeSeriesPretrainModel


from src.models.specialist.features import (
    ARRHYTHMIA_DESCRIPTIONS, ECG_ARRHYTHMIA_DESCRIPTIONS, FS,
    extract_ppg_features, extract_ecg_features,
)


_PLOT_FIG = None   # reuse a persistent figure (avoids per-call subplots(); forward is single-threaded)

def generate_ppg_image(signal: np.ndarray, peak_indices: list) -> PIL.Image.Image:
    """Plot signal (PPG or ECG) with R-peak markers -> PIL Image (reuses a persistent figure)."""
    global _PLOT_FIG
    if _PLOT_FIG is None:
        _PLOT_FIG = plt.figure(figsize=(8, 2), dpi=112)   # ~896x224px
    fig = _PLOT_FIG
    fig.clear()
    ax = fig.add_subplot(111)
    ax.plot(signal, color='#4fa3e0', lw=1.0)
    if peak_indices:
        px = np.array(peak_indices, dtype=int)
        px = px[(px >= 0) & (px < len(signal))]
        if len(px):
            ax.scatter(px, signal[px], color='red', s=25, zorder=5)
    ax.set_xlim(0, len(signal) - 1)
    ax.set_ylim(-0.05, 1.1)
    ax.axis('off')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.02, facecolor='white')
    buf.seek(0)
    return PIL.Image.open(buf).convert('RGB')


class Perceiver(nn.Module):
    """PPG signal embedding → LLM token space bridge.

    perceiver_type="simple":
        Linear projection only (d_proj → hidden_size).
        Lightweight; just maps dimensions.

    perceiver_type="attention":
        Learnable query tokens attend over signal patches, then project.
        Richer signal-language alignment; more parameters.
        Matches the structure used in prior training checkpoints.
    """

    def __init__(self,
                 hidden_size: int,
                 d_proj: int,
                 perceiver_type: str = "simple",
                 num_query_tokens: int = 32):
        super().__init__()
        self.perceiver_type = perceiver_type

        self.local_word_proj = nn.Linear(d_proj, hidden_size)
        nn.init.xavier_uniform_(self.local_word_proj.weight)
        nn.init.zeros_(self.local_word_proj.bias)

        if perceiver_type == "attention":
            # Learnable query tokens that attend over signal patches
            self.fix_prompt_embeddings = nn.Parameter(
                torch.randn(1, num_query_tokens, hidden_size) * 0.02
            )
            self.local_attention = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=8,
                batch_first=True,
            )

    def process_local_embeddings(self, local_embeddings: torch.Tensor) -> torch.Tensor:
        """
        local_embeddings: (num_patches, d_proj)
        returns: (num_patches, hidden_size)
        """
        projected = self.local_word_proj(local_embeddings)  # (T, hidden_size)

        if self.perceiver_type == "attention":
            # query: learnable prompt  |  key/value: projected signal patches
            projected_3d = projected.unsqueeze(0)                  # (1, T, H)
            query = self.fix_prompt_embeddings.expand(1, -1, -1)   # (1, Q, H)
            attended, _ = self.local_attention(
                query, projected_3d, projected_3d
            )                                                       # (1, Q, H)
            # interpolate back to original patch count so hint token count matches
            attended = F.interpolate(
                attended.permute(0, 2, 1),
                size=projected.shape[0],
                mode='linear', align_corners=False
            ).permute(0, 2, 1).squeeze(0)                          # (T, H)
            return attended

        return projected


class Specialist(nn.Module):
    def __init__(
        self,
        config: Any,
    ) -> None:
        """Initialize Specialist model.
        
        Args:
            config: Configuration object containing model parameters.
        """
        super().__init__()
        self.config = config
        
        # Load LLaVA model and processor
        hf_token = os.environ.get('HF_TOKEN', config.get('token', '')) or None
        self.model = LlavaForConditionalGeneration.from_pretrained(
            config['model_name'],
            torch_dtype=torch.bfloat16 if config['mixed_precision'] else torch.float32,
            token=hf_token
        )
        processor = LlavaProcessor.from_pretrained(config['model_name'], token=hf_token)
        self.tokenizer = processor.tokenizer
        self.image_processor = processor.image_processor

        # Add special tokens
        special_tokens = ['<|local_hint|>']
        self.tokenizer.add_special_tokens({'additional_special_tokens': special_tokens})
        self.model.resize_token_embeddings(len(self.tokenizer))

        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Convenience references into nested structure
        self._llava_model   = self.model.model          # LlavaModel
        self._language_model = self.model.model.language_model  # LLaMA

        # Image token info
        self.image_token_id = self.model.config.image_token_index
        # num_image_tokens will be set on first forward from actual image features shape
        self.num_image_tokens = None

        # Initialize model components
        self.num_patches = config['num_patches']
        self.patch_size = config['patch_size']
        self.max_batch_size = config['max_batch_size']

        # signal type (ppg|ecg): branches prompt / taxonomy / image label
        self.signal_type = str(config.get('signal_type', 'ppg')).lower()
        self._sig_label = 'ECG' if self.signal_type == 'ecg' else 'PPG'
        self._arr_desc = ECG_ARRHYTHMIA_DESCRIPTIONS if self.signal_type == 'ecg' else ARRHYTHMIA_DESCRIPTIONS

        # Initialize Perceiver module (maps ts_encoder patch token(d_model) -> LLM hidden_size)
        # MAE downstream uses the encoder patch tokens (dim=d_model) directly, so input dim = d_model.
        # perceiver_type: "simple" (linear only) | "attention" (cross-attention, richer alignment)
        self.perceiver = Perceiver(
            hidden_size=self._language_model.config.hidden_size,
            d_proj=config['d_model'],
            perceiver_type=config.get('perceiver_type', 'simple'),
            num_query_tokens=config.get('num_query_tokens', 32),
        )

        self.local_hint_token_id = self.tokenizer.convert_tokens_to_ids('<|local_hint|>')
    
    def get_device(self) -> torch.device:
        """Get the device of the model's parameters."""
        return next(self.parameters()).device



    def generate_input_ids_and_labels(self,
                                      questions: List[str],
                                      answers: List[str],
                                      ori_timeseries: List[torch.Tensor],
                                      orig_lens: List[int],
                                      r_peaks: List = None,
                                      images: List[PIL.Image.Image] = None,
                                      features: List = None,
                                      ablation_mode: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = len(questions)
        question_prompts = []
        answer_prompts = []

        for i in range(batch_size):

            num_local_hint_tokens = orig_lens[i] // self.patch_size

            if ablation_mode == "wo_local_hint":
                local_hint_tokens = ""
            else:
                local_hint_tokens = "<|local_hint|>" * num_local_hint_tokens

            # subsample the raw signal per patch
            sig = ori_timeseries[i]
            if isinstance(sig, torch.Tensor):
                sig_np = sig.cpu().numpy()
            else:
                sig_np = np.array(sig)

            str_time_series = ', '.join(
                f'{(x * 100):.0f}' for x in sig_np[::self.patch_size].tolist()
            )
            if ablation_mode == "wo_windows":
                str_time_series_text = "(removed)"
            else:
                str_time_series_text = str_time_series

            labeled = r_peaks[i] if (r_peaks is not None and r_peaks[i] is not None) else None
            if features is not None and i < len(features) and features[i] is not None:
                fdict = features[i]                                   # use cached feature (skip recompute)
                ppg_features = fdict.get('feature_str', '')
                peak_coords = fdict.get('peak_coords', [])
                clinical_reasoning = fdict.get('reasoning', '')
            elif self.signal_type == 'ecg':
                ppg_features, peak_coords, clinical_reasoning = extract_ecg_features(sig_np, labeled_peaks=labeled)
            else:
                ppg_features, peak_coords, clinical_reasoning = extract_ppg_features(sig_np, labeled_peaks=labeled)
            peak_str = str(peak_coords) if peak_coords else "N/A"

            n_img = self.num_image_tokens if self.num_image_tokens is not None else 576
            image_placeholder = self.tokenizer.decode([self.image_token_id]) * n_img

            question_prompt = f"""{image_placeholder}
You are an {self._sig_label} signal analysis system. The image above shows the {self._sig_label} waveform with red markers at detected R-peaks.

The signal is min-max normalized with {orig_lens[i]} samples (index 0 to {orig_lens[i] - 1}).

{self._arr_desc}

Extracted Features: {ppg_features}
R-Peak Coordinates (index, amplitude): {peak_str}
Signal Values: {str_time_series_text}
Morphological Hints: {local_hint_tokens}

Clinical Reasoning:
{clinical_reasoning}

Question: {questions[i]}
Answer in 2-3 sentences.
Answer:"""
            question_prompts.append(question_prompt)
            answer_prompts.append(answers[i])  # "Answer:" prefix is already in question_prompt

        eos_id = self.tokenizer.eos_token_id
        eos_tensor = torch.tensor([[eos_id]] * batch_size)  # (B, 1)

        # generous max_length (3072) so image(576)+hint+features+reasoning are not truncated.
        # right-truncation drops the tail (question/reasoning) first, preserving the leading image/hint tokens.
        question_input = self.tokenizer(
            question_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3072,
            add_special_tokens=True
        )
        answer_input = self.tokenizer(
            answer_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            add_special_tokens=False  # no BOS inside the answer
        )

        # Structure: [question | answer | EOS]
        full_input_ids = torch.cat([
            question_input['input_ids'],
            answer_input['input_ids'],
            eos_tensor,
        ], dim=1)
        full_attention_mask = torch.cat([
            question_input['attention_mask'],
            answer_input['attention_mask'],
            torch.ones(batch_size, 1),
        ], dim=1)
        # Loss only on answer + EOS, question is masked with -100
        full_labels = torch.cat([
            torch.full_like(question_input['input_ids'], -100),
            answer_input['input_ids'],
            eos_tensor,
        ], dim=1)

        # Mask padding tokens in answer from loss
        full_labels[full_labels == self.tokenizer.pad_token_id] = -100

        question_length = question_input['input_ids'].shape[1]

        # Process images with CLIP image processor
        if images is not None:
            pixel_values = self.image_processor(images=images, return_tensors='pt')['pixel_values']
        else:
            # Blank white images as fallback
            blank = PIL.Image.new('RGB', (336, 336), color=(255, 255, 255))
            pixel_values = self.image_processor(images=[blank] * batch_size, return_tensors='pt')['pixel_values']

        return full_input_ids, full_attention_mask, full_labels, question_length, pixel_values
     
    def get_hint_embeddings(self,
                            input_ids: torch.Tensor,
                            local_embeddings: torch.Tensor,
                            orig_lens: List[int],
                            pixel_values: torch.Tensor,
                            attention_mask: torch.Tensor,
                            labels: torch.Tensor):
        """Build final inputs_embeds:
        1. Get text embeddings from LLM embedding table
        2. Inject ts-encoder features at <|local_hint|> positions
        3. Get image features from vision tower and replace <image> token positions
        input_ids already has num_image_tokens <image> placeholders, so no sequence expansion needed.
        """
        device = self.get_device()
        batch_size = local_embeddings.shape[0]

        # Step 1: Get initial embeddings from LLM embedding table
        embed_fn = self._llava_model.get_input_embeddings()
        inputs_embeds = embed_fn(input_ids)  # (B, L, H)

        # Step 2: Inject local hint token embeddings (ts-encoder features)
        local_norms, text_norms = [], []
        for i in range(batch_size):
            current_input_ids = input_ids[i]
            target_patches = orig_lens[i] // self.patch_size

            def _interp(emb):
                return F.interpolate(
                    emb.unsqueeze(0).permute(0, 2, 1),
                    size=target_patches, mode='linear', align_corners=False
                ).permute(0, 2, 1).squeeze(0)

            local_hint_positions = (current_input_ids == self.local_hint_token_id).nonzero(as_tuple=True)[0]
            proj_local = self.perceiver.process_local_embeddings(_interp(local_embeddings[i]))
            proj_local_used = proj_local[:len(local_hint_positions)].to(inputs_embeds.dtype)
            inputs_embeds[i, local_hint_positions] = proj_local_used
            local_norms.append(proj_local_used.norm(dim=-1).mean().item())

            all_pos = torch.arange(current_input_ids.shape[0], device=current_input_ids.device)
            non_hint_mask = torch.ones(all_pos.shape[0], dtype=torch.bool, device=current_input_ids.device)
            non_hint_mask[local_hint_positions] = False
            text_norms.append(inputs_embeds[i, all_pos[non_hint_mask]].norm(dim=-1).mean().item())

        hint_stats = {
            'local_hint_norm': sum(local_norms) / len(local_norms) if local_norms else 0.0,
            'text_token_norm': sum(text_norms) / len(text_norms) if text_norms else 0.0,
        }

        # Step 3: Get image features and inject at <image> token positions
        # input_ids already has num_image_tokens <image> placeholders per image
        pixel_values = pixel_values.to(device=device, dtype=inputs_embeds.dtype)
        image_features = self._llava_model.get_image_features(
            pixel_values=pixel_values,
            vision_feature_layer=self.model.config.vision_feature_layer,
            vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
        )
        if isinstance(image_features, (list, tuple)):
            image_features = torch.cat(image_features, dim=0)
        image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
        # image_features: (B * n_img, H) -> reshape to (B, n_img, H)
        n_img = image_features.shape[0] // batch_size
        if self.num_image_tokens is None:
            self.num_image_tokens = n_img
        image_features = image_features.view(batch_size, n_img, -1)

        for i in range(batch_size):
            img_positions = (input_ids[i] == self.image_token_id).nonzero(as_tuple=True)[0]
            if len(img_positions) > 0:
                n = min(len(img_positions), n_img)
                inputs_embeds[i, img_positions[:n]] = image_features[i, :n]

        return inputs_embeds, attention_mask, labels, hint_stats

    def forward(self,
                local_embeddings: torch.Tensor,
                ori_timeseries: List[torch.Tensor],
                orig_lens: List[int],
                questions: List[str],
                answers: List[str],
                r_peaks: List = None,
                images: List[PIL.Image.Image] = None,
                features: List = None,
                return_logits: Optional[bool] = False,
                ablation_mode: Optional[str] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_ids, attention_mask, labels, question_length, pixel_values = self.generate_input_ids_and_labels(
            questions=questions,
            answers=answers,
            ori_timeseries=ori_timeseries,
            orig_lens=orig_lens,
            r_peaks=r_peaks,
            images=images,
            features=features,
            ablation_mode=ablation_mode
        )

        device = self.get_device()
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        inputs_embeds, attention_mask, labels, hint_stats = self.get_hint_embeddings(
            input_ids=input_ids,
            local_embeddings=local_embeddings,
            orig_lens=orig_lens,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            labels=labels,
        )

        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )

        if return_logits:
            return outputs.loss, outputs.logits, hint_stats
        else:
            return outputs.loss, hint_stats

    def generate(self,
                 local_embeddings: torch.Tensor,
                 ori_timeseries: List[torch.Tensor],
                 orig_lens: List[int],
                 questions: List[str],
                 answers: List[str],
                 r_peaks: List = None,
                 images: List[PIL.Image.Image] = None,
                 features: List = None,
                 ablation_mode: Optional[str] = None) -> List[str]:
        input_ids, attention_mask, labels, question_length, pixel_values = self.generate_input_ids_and_labels(
            questions=questions,
            answers=answers,
            ori_timeseries=ori_timeseries,
            orig_lens=orig_lens,
            r_peaks=r_peaks,
            images=images,
            features=features,
            ablation_mode=ablation_mode
        )

        device = self.get_device()
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        # Build full inputs_embeds (question portion only for generation)
        # We pass dummy labels (all -100) since we only need embeddings
        dummy_labels = torch.full_like(labels, -100)
        inputs_embeds, attention_mask, _, _ = self.get_hint_embeddings(
            input_ids=input_ids,
            local_embeddings=local_embeddings,
            orig_lens=orig_lens,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            labels=dummy_labels,
        )

        # question_length already includes the expanded image tokens
        generate_kwargs = dict(
            do_sample=False,
            num_beams=5,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
            length_penalty=1,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        outputs = self.model.generate(
            inputs_embeds=inputs_embeds[:, :question_length, :],
            attention_mask=attention_mask[:, :question_length],
            max_new_tokens=250,
            min_new_tokens=30,
            **generate_kwargs
        )
        outputs_word = [self.tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
        return outputs_word

    def _get_most_likely_text(
        self,
        outputs: torch.Tensor,
        skip_special_tokens: bool = True
    ) -> Union[str, List[str]]:
        """Get the most likely text from model outputs.
        
        Args:
            outputs: Model outputs containing logits.
            tokenizer: Tokenizer for decoding.
            skip_special_tokens: Whether to skip special tokens in decoding.
        
        Returns:
            Decoded text or list of decoded texts.
        """
        if hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs[0]
            
        predicted_token_ids = logits.argmax(dim=-1)
        tokenizer = self.tokenizer
        if predicted_token_ids.dim() > 1:
            texts = []
            for ids in predicted_token_ids:
                text = tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
                texts.append(text)
            return texts
        else:
            return tokenizer.decode(predicted_token_ids, skip_special_tokens=skip_special_tokens)


class SpecialistCombinedModel(nn.Module):

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.specialist_cfg=config['llm_config']
        self.pretrained_ts_cfg=config['ts_config']
        self.pretrained_model_path=config['pretrained_tsmodel_path']

        self.specialist_cfg['num_patches'] = self.pretrained_ts_cfg['target_length'] // self.pretrained_ts_cfg['patch_size']
        self.specialist_cfg['patch_size'] = self.pretrained_ts_cfg['patch_size']

        self.specialist = Specialist(self.specialist_cfg)

        self.ts_pretrain_model=PPGTimeSeriesPretrainModel(
            d_model=self.pretrained_ts_cfg['d_model'],
            d_state=self.pretrained_ts_cfg['d_state'],
            d_conv=self.pretrained_ts_cfg['d_conv'],
            d_proj=self.pretrained_ts_cfg['d_proj'],
            patch_size=self.pretrained_ts_cfg['patch_size'],
            num_layers=self.pretrained_ts_cfg['num_layers'],
            num_heads=self.pretrained_ts_cfg['num_heads'],
            d_ff_dropout=self.pretrained_ts_cfg['d_ff_dropout'],
            use_rope=self.pretrained_ts_cfg['use_rope'],
            num_features=self.pretrained_ts_cfg['num_features'],
            exp_ratio=self.pretrained_ts_cfg['exp_ratio'],
            target_length=self.pretrained_ts_cfg['target_length'],
            mask_ratio=self.pretrained_ts_cfg['mask_ratio'],
            activation=self.pretrained_ts_cfg['activation'],
        )
    
        self._load_pretrained_ts_model(self.pretrained_model_path)

        # when the encoder is frozen, set requires_grad=False explicitly (no_grad alone trips FSDP,
        # which otherwise sees grad-less trainable params). Freeze everything, incl. dead d_state/d_conv.
        if not self.specialist_cfg.get('enable_ts_train', False):
            self.ts_pretrain_model.requires_grad_(False)
            self.ts_pretrain_model.eval()
            n_frozen = sum(p.numel() for p in self.ts_pretrain_model.parameters())
            print(f"[*] ts encoder frozen (requires_grad=False), {n_frozen/1e6:.1f}M params")

        # under mixed precision, cast the whole model to bf16.
        # FSDP flat-param requires a uniform dtype: mixing LLaVA (loaded bf16) + custom projection/
        # perceiver (fresh fp32) + encoder (fp32) raises "Must flatten tensors with uniform dtype".
        # A single bf16 cast unifies them (and halves memory). Harmless under DDP too (dtypes still match).
        if self.specialist_cfg.get('mixed_precision', False):
            self.to(torch.bfloat16)
            print("[*] combined model -> bf16 (uniform dtype)")

    def train(self, mode: bool = True):
        # Lightning recursively calls .train() each epoch, which would put the frozen encoder back in
        # train mode (dropout on -> nondeterministic hints). Keep a frozen encoder always in eval.
        super().train(mode)
        if not self.specialist_cfg.get('enable_ts_train', False):
            self.ts_pretrain_model.eval()
        return self

    def _load_pretrained_ts_model(self, path: str):
        print(f"[*] load pretrained weight: {path}")
        checkpoint = torch.load(path, map_location='cpu')
        
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace('pretrain_encoder_', '') 
            name = name.replace('model.', '')
            name = name.replace('ts_pretrain_model.', '')
            
            new_state_dict[name] = v
        
        msg = self.ts_pretrain_model.load_state_dict(new_state_dict, strict=False)

        # strict=False silently ignores key mismatches -> risk of training a randomly-initialized encoder.
        # Check the actually-loaded fraction and warn/abort loudly if most weights are missing.
        n_model = sum(1 for _ in self.ts_pretrain_model.state_dict())
        n_missing = len(msg.missing_keys)
        loaded = n_model - n_missing
        print(f"[*] encoder load: {loaded}/{n_model} params loaded, "
              f"missing={n_missing}, unexpected={len(msg.unexpected_keys)}")
        if n_missing > 0:
            print(f"    (missing e.g.: {msg.missing_keys[:5]})")
        if loaded < 0.5 * n_model:
            raise RuntimeError(
                f"[FATAL] only {100*loaded/n_model:.0f}% of encoder weights loaded -- suspect key renaming/config mismatch. "
                f"Check that the stage1 config (ts_config) matches this config and that the checkpoint path is correct.")
    
    def forward(self,
                batch_obj: dict, 
                attention_masks: torch.Tensor,
                return_logits: Optional[bool] = False,
                ablation_mode: Optional[str] = None) -> torch.Tensor:
        """Forward pass for the combined model.
        
        Args:
            padded_sequences: Padded time series sequences
            attention_masks: Attention masks for the sequences
            questions: List of questions
            answers: List of answers
            start_indices: Start indices for local embeddings
            end_indices: End indices for local embeddings
            return_logits: Whether to return logits along with loss
            
        Returns:
            Loss tensor (and optionally logits)
        """
        # Generate embeddings using pretrain model
        # Check if ts training is enabled

        questions = batch_obj.questions
        answers = batch_obj.answers
        ori_timeseries = batch_obj.ori_timeseries
        orig_lens = batch_obj.orig_lens
        r_peaks = batch_obj.r_peaks

        # use the pre-rendered image from the batch if present, else render on the fly
        images = getattr(batch_obj, 'images', None)
        if images is None or any(im is None for im in images):
            images = []
            for i in range(len(ori_timeseries)):
                sig = ori_timeseries[i]
                sig_np = sig.cpu().numpy() if isinstance(sig, torch.Tensor) else np.array(sig)
                peaks = r_peaks[i] if (r_peaks is not None and r_peaks[i] is not None) else []
                images.append(generate_ppg_image(sig_np, peaks))

        # skip the encoder when a cached embedding is present (frozen -> fixed output)
        pre_emb = getattr(batch_obj, 'local_embeddings', None)
        if pre_emb is not None:
            local_embeddings = pre_emb.to(self.specialist.get_device())
        else:
            if not self.config['llm_config']['enable_ts_train']:
                with torch.no_grad():
                    local_embeddings = self.ts_pretrain_model.get_local_embeddings(
                        batch_obj, attention_mask=attention_masks)
            else:
                local_embeddings = self.ts_pretrain_model.get_local_embeddings(
                    batch_obj, attention_mask=attention_masks)
            # encode() returns (B, num_patches, d_model) -- no squeeze needed.

        axis_out = self.specialist(
            local_embeddings=local_embeddings,
            ori_timeseries=ori_timeseries,
            orig_lens=orig_lens,
            questions=questions,
            answers=answers,
            r_peaks=r_peaks,
            images=images,
            features=getattr(batch_obj, 'features', None),
            return_logits=return_logits,
            ablation_mode=ablation_mode
        )

        if return_logits:
            llm_loss, logits, hint_stats = axis_out
        else:
            llm_loss, hint_stats = axis_out

        loss_dict = {
            'llm_loss': llm_loss,
            **hint_stats,
        }
        if return_logits:
            return llm_loss, logits, loss_dict
        return llm_loss, loss_dict
    
    def generate(self,
                 batch_obj: dict,
                 attention_masks: torch.Tensor,
                 return_logits: Optional[bool] = False,
                 ablation_mode: Optional[str] = None) -> Tuple[List[str], Optional[List[torch.Tensor]]]:
        """Generate responses using the combined model.
        
        Args:
            padded_sequences: Padded time series sequences
            attention_masks: Attention masks for the sequences
            questions: List of questions
            answers: List of answers (used for prompt formatting)
            start_indices: Start indices for local embeddings
            end_indices: End indices for local embeddings
            
        Returns:
            Generated text responses
        """

        questions = batch_obj.questions
        answers = batch_obj.answers
        ori_timeseries = batch_obj.ori_timeseries
        orig_lens = batch_obj.orig_lens
        r_peaks = batch_obj.r_peaks

        images = getattr(batch_obj, 'images', None)
        if images is None or any(im is None for im in images):
            images = []
            for i in range(len(ori_timeseries)):
                sig = ori_timeseries[i]
                sig_np = sig.cpu().numpy() if isinstance(sig, torch.Tensor) else np.array(sig)
                peaks = r_peaks[i] if (r_peaks is not None and r_peaks[i] is not None) else []
                images.append(generate_ppg_image(sig_np, peaks))

        pre_emb = getattr(batch_obj, 'local_embeddings', None)
        if pre_emb is not None:
            local_embeddings = pre_emb.to(self.specialist.get_device())
        else:
            with torch.no_grad():
                local_embeddings = self.ts_pretrain_model.get_local_embeddings(
                    batch_obj, attention_mask=attention_masks)
                # encode() returns (B, num_patches, d_model) -- no squeeze needed.

        answer = self.specialist.generate(
            local_embeddings=local_embeddings,
            ori_timeseries=ori_timeseries,
            orig_lens=orig_lens,
            questions=questions,
            answers=answers,
            r_peaks=r_peaks,
            images=images,
            features=getattr(batch_obj, 'features', None),
            ablation_mode=ablation_mode
        )
        return answer