from nemo.collections.llm.gpt.data.fine_tuning import FineTuningDataModule
from nemo.lightning.data import WrappedDataLoader
from nemo.lightning.pytorch.plugins import MegatronDataSampler
from torch.utils.data import random_split
import torch
from transformers import AutoTokenizer

from typing import Optional, Tuple, List

from data_loader import ResearchPlanDataset


def apply_chat_format(
    tokenizer,
    prompt_text: str,
    response_text: str,
) -> Tuple[List[int], int]:
    """
    Apply chat template formatting to prompt and response.

    Args:
        tokenizer: HuggingFace tokenizer with chat_template support
        prompt_text: The user prompt/instruction text
        response_text: The assistant response text

    Returns:
        Tuple of (full_token_ids, prompt_length) where prompt_length is the
        number of tokens before the assistant's response (to be masked for loss)
    """
    # Build messages in chat format
    messages = [
        {"role": "user", "content": prompt_text},
        {"role": "assistant", "content": response_text}
    ]

    # Check if tokenizer has a chat template
    if not hasattr(tokenizer, 'apply_chat_template') or tokenizer.chat_template is None:
        # Fallback: no chat template available, use raw concatenation
        prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
        response_ids = tokenizer(response_text, add_special_tokens=False)["input_ids"]
        full_ids = prompt_ids + response_ids
        return full_ids, len(prompt_ids)

    # Apply chat template to get the full formatted conversation
    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    # Get the prompt-only portion (with generation prompt to include assistant header)
    # This tells us where the assistant's actual response content starts
    prompt_only_messages = [{"role": "user", "content": prompt_text}]
    prompt_ids = tokenizer.apply_chat_template(
        prompt_only_messages,
        tokenize=True,
        add_generation_prompt=True,  # Include the assistant header
    )

    prompt_len = len(prompt_ids)

    return full_ids, prompt_len

def pad_to_multiple(x: torch.Tensor, multiple: int, pad_value: int):
    length = x.numel()
    padded_len = ((length + multiple - 1) // multiple) * multiple
    if padded_len == length:
        return x
    pad = torch.full(
        (padded_len - length,),
        pad_value,
        dtype=x.dtype,
        device=x.device,
    )
    return torch.cat([x, pad], dim=0)

def pad_to_len(x, length, pad_value):
    if x.size(0) == length:
        return x
    pad = torch.full(
        (length - x.size(0),),
        pad_value,
        dtype=x.dtype,
        device=x.device,
    )
    return torch.cat([x, pad], dim=0)


def collate_research_plan(batch, tokenizer, max_seq_len):
    # Effective CP slicing factor = 2 * cp_size = 16 in your run
    CP_MULTIPLE = 16

    tokens_list = []
    labels_list = []
    loss_mask_list = []

    for ex in batch:
        # Apply chat-based formatting using the tokenizer's chat template
        full_ids, prompt_len = apply_chat_format(
            tokenizer,
            ex.prompt_text,
            ex.research_plan,
        )

        # Ensure EOS token is at the end if not already present
        if full_ids[-1] != tokenizer.eos_token_id:
            full_ids = full_ids + [tokenizer.eos_token_id]

        # For causal LM training: tokens are input, labels are shifted by 1
        # tokens[i] should predict labels[i] = tokens[i+1]
        tokens = full_ids[:-1]

        # Labels: mask the prompt portion (before assistant response)
        # prompt_len tokens are masked, then we predict the response tokens
        labels = (
            [-100] * (prompt_len - 1)
            + full_ids[prompt_len:]
        )

        # Truncate
        tokens = tokens[:max_seq_len]
        labels = labels[:max_seq_len]

        # Convert + CP-safe padding
        # CP in megatron requires each sequence to be a multiple of CP * 2
        # This is due to how sequences are split across devices
        tokens = pad_to_multiple(
            torch.tensor(tokens, dtype=torch.long),
            CP_MULTIPLE,
            tokenizer.pad_token_id,
        )
        labels = pad_to_multiple(
            torch.tensor(labels, dtype=torch.long),
            CP_MULTIPLE,
            -100,
        )

        loss_mask = (labels != -100).float()

        tokens_list.append(tokens)
        labels_list.append(labels)
        loss_mask_list.append(loss_mask)
    
    max_len = max(t.size(0) for t in tokens_list)
    
    tokens = torch.stack([
        pad_to_len(t, max_len, tokenizer.pad_token_id)
        for t in tokens_list
    ])

    labels = torch.stack([
        pad_to_len(l, max_len, -100)
        for l in labels_list
    ])

    loss_mask = torch.stack([
        pad_to_len(m, max_len, 0.0)
        for m in loss_mask_list
    ])

    # Stack → [B, S]
    tokens = torch.stack(tokens_list, dim=0)
    labels = torch.stack(labels_list, dim=0)
    loss_mask = torch.stack(loss_mask_list, dim=0)

    B, S = tokens.shape

    position_ids = torch.arange(S, dtype=torch.long, device=tokens.device)
    position_ids = position_ids.unsqueeze(0).expand(B, -1)

    # Optional causal attention mask: [B, 1, S, S]
    causal = torch.tril(
        torch.ones((S, S), device=tokens.device, dtype=torch.bool)
    )
    attention_mask = causal.unsqueeze(0).unsqueeze(0)  # [1,1,S,S]
    attention_mask = attention_mask.expand(B, -1, -1, -1)

    assert tokens.ndim == 2
    assert labels.ndim == 2
    assert loss_mask.ndim == 2
    assert position_ids.ndim == 2
    assert attention_mask.ndim == 4

    assert tokens.shape == labels.shape == loss_mask.shape == position_ids.shape
    assert tokens.shape[1] % CP_MULTIPLE == 0

    return {
        "tokens": tokens,
        "labels": labels,
        "loss_mask": loss_mask,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
    }


class ResearchPlanDataModule(FineTuningDataModule):
    def __init__(
        self,
        tokenizer_name: str,
        seq_length: int,
        micro_batch_size: int,
        global_batch_size: int,
        num_workers: int = 8,
        pin_memory: bool = True,
        trust_remote_code: bool = True,
        dataset_kwargs: dict | None = None,
        split_seed: int = 42,
        train_frac: float = 0.95,
        save_dir: Optional[str] = None,
    ):
        super().__init__(
            dataset_root=".",  # unused, but required
            seq_length=seq_length,
            tokenizer=None,  # we construct it dynamically
            micro_batch_size=micro_batch_size,
            global_batch_size=global_batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        self.tokenizer_name = tokenizer_name
        self.trust_remote_code = trust_remote_code
        self.dataset_kwargs = dataset_kwargs or {}
        self.split_seed = split_seed
        self.train_frac = train_frac

        self.dataset = None
        self.train_ds = None
        self.val_ds = None

        self.save_dir = save_dir

    def setup(self, stage=None):
        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name,
            trust_remote_code=self.trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Dynamic dataset
        self.dataset = ResearchPlanDataset(**self.dataset_kwargs)

        n = len(self.dataset)
        n_train = int(self.train_frac * n)

        self.train_ds, self.val_ds = random_split(
            self.dataset,
            [n_train, n - n_train],
            generator=torch.Generator().manual_seed(self.split_seed),
        )

        if self.save_dir is not None:
            # Save valid example file locations
            self.val_ds.dataset.save_dataset(self.save_dir + "/val_dataset.pkl", self.val_ds.indices)
            self.train_ds.dataset.save_dataset(self.save_dir + "/train_dataset.pkl", self.train_ds.indices)

        # 🔑 THIS INITIALIZES num_microbatches
        self.data_sampler = MegatronDataSampler(
            seq_len=self.seq_length,
            micro_batch_size=self.micro_batch_size,
            global_batch_size=self.global_batch_size,
            rampup_batch_size=None,
            dataloader_type="batch",
        )

        # Required for Megatron scheduling
        self.max_train_samples = int(
            self.global_batch_size * self.trainer.max_steps * 1.005
        )


    def train_dataloader(self):
        return WrappedDataLoader(
            mode="train",
            dataset=self.train_ds,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=lambda b: collate_research_plan(
                b, self.tokenizer, self.seq_length
            ),
        )

    def val_dataloader(self):
        return WrappedDataLoader(
            mode="validation",
            dataset=self.val_ds,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=lambda b: collate_research_plan(
                b, self.tokenizer, self.seq_length
            ),
        )


def main():
    """
    Test function to verify chat-based formatting is applied correctly.

    This creates a synthetic example and runs it through the collate function,
    then decodes the tokens and labels back to text for inspection.
    """
    import argparse
    from dataclasses import dataclass

    parser = argparse.ArgumentParser(description="Test chat formatting for SFT data")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="google/gemma-3-4b-it",
        help="HuggingFace tokenizer name or path",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=True,
        help="Trust remote code for tokenizer",
    )
    args = parser.parse_args()

    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Tokenizer chat template: {tokenizer.chat_template}")
    print(f"EOS token: {repr(tokenizer.eos_token)} (id={tokenizer.eos_token_id})")
    print(f"PAD token: {repr(tokenizer.pad_token)} (id={tokenizer.pad_token_id})")
    print("-" * 80)

    # Create a synthetic example matching SFTExample structure
    @dataclass
    class MockExample:
        prompt_text: str
        research_plan: str

    example = MockExample(
        prompt_text="Given the list of cited papers below, create a research plan.\n\nCited Paper 0 [[12345]]:\nThis paper discusses neural networks.",
        research_plan="## Research Plan\n\n1. Build on the neural network approach from [[12345]]\n2. Implement new architecture\n3. Run experiments",
    )

    print("=" * 80)
    print("INPUT EXAMPLE")
    print("=" * 80)
    print(f"PROMPT TEXT:\n{example.prompt_text}")
    print("-" * 80)
    print(f"RESEARCH PLAN:\n{example.research_plan}")
    print("=" * 80)

    # Run through collate function with a batch of 1
    batch = [example]
    result = collate_research_plan(batch, tokenizer, args.max_seq_len)

    tokens = result["tokens"][0]  # First (only) example in batch
    labels = result["labels"][0]
    loss_mask = result["loss_mask"][0]

    print("\nCOLLATE OUTPUT")
    print("=" * 80)
    print(f"Tokens shape: {tokens.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Loss mask shape: {loss_mask.shape}")
    print(f"Non-masked token count (loss_mask sum): {loss_mask.sum().item():.0f}")

    # Decode tokens to text
    tokens_text = tokenizer.decode(tokens.tolist(), skip_special_tokens=False)
    print("\n" + "-" * 80)
    print("DECODED TOKENS (full input sequence):")
    print("-" * 80)
    print(tokens_text)

    # Decode labels (excluding -100 masked positions)
    valid_label_indices = labels != -100
    valid_labels = labels[valid_label_indices].tolist()
    labels_text = tokenizer.decode(valid_labels, skip_special_tokens=False)
    print("\n" + "-" * 80)
    print("DECODED LABELS (only non-masked, i.e., what the model learns to predict):")
    print("-" * 80)
    print(labels_text)

    # Show the boundary between masked and unmasked
    masked_count = (labels == -100).sum().item()
    print("\n" + "-" * 80)
    print(f"MASKING SUMMARY:")
    print(f"  Total tokens: {len(tokens)}")
    print(f"  Masked (prompt): {masked_count}")
    print(f"  Unmasked (response): {len(tokens) - masked_count}")
    print("-" * 80)

    # Show token-by-token breakdown for the first 50 and last 20 tokens
    print("\nTOKEN-BY-TOKEN BREAKDOWN (first 50 tokens):")
    print("-" * 80)
    print(f"{'Idx':>5} | {'Token ID':>10} | {'Label':>10} | {'Mask':>5} | Token Text")
    print("-" * 80)
    for i in range(min(50, len(tokens))):
        tok_id = tokens[i].item()
        lab = labels[i].item()
        mask = loss_mask[i].item()
        tok_text = tokenizer.decode([tok_id], skip_special_tokens=False)
        lab_str = str(lab) if lab != -100 else "MASKED"
        print(f"{i:>5} | {tok_id:>10} | {lab_str:>10} | {mask:>5.0f} | {repr(tok_text)}")

    if len(tokens) > 70:
        print("...")
        print("\nTOKEN-BY-TOKEN BREAKDOWN (last 20 tokens):")
        print("-" * 80)
        for i in range(len(tokens) - 20, len(tokens)):
            tok_id = tokens[i].item()
            lab = labels[i].item()
            mask = loss_mask[i].item()
            tok_text = tokenizer.decode([tok_id], skip_special_tokens=False)
            lab_str = str(lab) if lab != -100 else "MASKED"
            print(f"{i:>5} | {tok_id:>10} | {lab_str:>10} | {mask:>5.0f} | {repr(tok_text)}")

    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
