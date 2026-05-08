import os
from nemo.collections import llm

def main():
    llm.import_ckpt(
        model=llm.Qwen3Model(llm.Qwen3Config4B()),
        source="hf://Qwen/Qwen3-4B-Instruct-2507",
        output_path="/lustre/fs0/scratch/jmooney/.cache/nemo/models/Qwen/Qwen3-4B",
        overwrite=True
    )
    
    llm.import_ckpt(
        model=llm.Qwen3Model(llm.Qwen3Config30B_A3B()),
        source="hf://Qwen/Qwen3-30B-A3B-Instruct-2507",
        output_path="/lustre/fs0/scratch/jmooney/.cache/nemo/models/Qwen/Qwen3-30B-A3B-Instruct-2507",
        overwrite=True
    )

    llm.import_ckpt(
        model=llm.GPTOSSModel(llm.GPTOSSConfig20B()),
        source="hf://openai/gpt-oss-20b",
        output_path="/lustre/fs0/scratch/jmooney/.cache/nemo/models/openai/gpt-oss-20b",
        overwrite=True
    )

    os.environ.pop("NVTE_FLASH_ATTN", None)
    os.environ.pop("NVTE_FUSED_ATTN", None)
    os.environ.pop("NVTE_UNFUSED_ATTN", None)

    llm.import_ckpt(
        model=llm.Gemma3Model(llm.Gemma3Config4B()),
        source="hf://google/gemma-3-4b-it",
        output_path="/lustre/fs0/scratch/jmooney/.cache/nemo/models/google/gemma-3-4b-it",
        overwrite=True
    )

    llm.import_ckpt(
        model=llm.Gemma3Model(llm.Gemma3Config27B()),
        source="hf://google/gemma-3-27b-it",
        output_path="/lustre/fs0/scratch/jmooney/.cache/nemo/models/google/gemma-3-27b-it",
        overwrite=True
    )


    llm.import_ckpt(
        model=llm.Gemma3Model(llm.Gemma3Config27B()),
        source="hf://google/gemma-3-27b-it",
        output_path="/lustre/fs0/scratch/jmooney/.cache/nemo/models/google/gemma-3-27b-it",
        overwrite=True
    )



if __name__ == "__main__":
    main()
