from torch.utils.data import Dataset
import re
from approx_finetuner import TrainingArgs, ApproxCausalLMTrainer
from typing import Dict, Any, List


class MagpieReasoningDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, max_length: int = 1024):
        self.hf_dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self):
        return len(self.hf_dataset)

    def _build_prompt(self, question: str) -> str:
        return f"Instruction: {question.strip()}\nAnswer step-by-step:"

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.hf_dataset[idx]
        
        conversations = item["conversations"]
        
        question = ""
        answer = ""
        
        for turn in conversations:
            if turn["from"] == "human":
                question = turn["value"].strip()
            elif turn["from"] == "gpt":
                answer = turn["value"].strip()

        final_number = self._extract_last_number(answer)

        prompt_prefix = self._build_prompt(question)
        full_text = prompt_prefix + " " + answer + self.tokenizer.eos_token

        return {
            "question": question,
            "answer_text": answer,
            "answer_final_num": final_number,
            "prompt_prefix": prompt_prefix,
            "full_text": full_text,
            "idx": idx,
        }

    @staticmethod
    def _extract_last_number(text: str):
        if not text:
            return None
        pattern = r"(?:####|Answer:|Final answer:)\s*(-?\d+(?:[\s,.]\d+)*)"
        nums = re.findall(pattern, text)
        if not nums:
            return None
        try:
            raw_num = nums[0].strip()
            if ',' in raw_num and '.' not in raw_num:
                raw_num = raw_num.replace(',', '.')
            elif ',' in raw_num and '.' in raw_num:
                raw_num = raw_num.replace(',', '')
            raw_num = raw_num.replace(' ', '')
            if raw_num.endswith('.'):
                raw_num = raw_num[:-1]
            return float(raw_num)
        except Exception:
            return None

    def collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        full_texts = [item["full_text"] for item in batch]

        encoded = self.tokenizer(
            full_texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
            add_special_tokens=False,
        )

        input_ids = encoded["input_ids"]
        labels = input_ids.clone()

        pad_id = self.tokenizer.pad_token_id
        labels[labels == pad_id] = -100

        encoded["labels"] = labels
        encoded["questions"] = [item["question"] for item in batch]
        encoded["answer_texts"] = [item["answer_text"] for item in batch]
        encoded["prompts"] = [item["prompt_prefix"] for item in batch]
        encoded["indices"] = [item["idx"] for item in batch]
        encoded["answer_final_num"] = [item["answer_final_num"] for item in batch]

        return encoded
