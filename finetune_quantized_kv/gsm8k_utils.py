from torch.utils.data import Dataset
import re
from approx_finetuner import TrainingArgs, ApproxCausalLMTrainer
from typing import Dict, Any, List
import time

SYSTEM_PROMPT_GSM8K = (
    "You are a helpful math tutor. Solve the problem step by step and give the final numeric answer in format '####Answer:'.\n\n"
    "Problem: {question}\n"
)

class GSM8KDataset(Dataset):

    def __init__(self, hf_dataset, tokenizer, max_length: int = 1024):
        self.hf_dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self):
        return len(self.hf_dataset)

    def _build_prompt(self, question: str) -> str:
        return SYSTEM_PROMPT_GSM8K.format(question=question.strip())

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.hf_dataset[idx]
        question = item["question"]
        answer = item["answer"].strip()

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
            pattern = r"-?\d+(?:[.,]\d+)?"
            nums = re.findall(pattern, text)
            if not nums:
                return None

            raw_num = nums[-1].strip()
        else:
            raw_num = nums[0].strip()

        try:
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
        attention_mask = encoded["attention_mask"]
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


def gsm8k_generation_eval(
    eval_dataset,
    trainer: ApproxCausalLMTrainer,
    num_samples: int = 5,
) -> Dict[str, float]:

    model = trainer.model
    tokenizer = trainer.tokenizer
    device = trainer.device

    model.eval()
    model.half()

    n = min(num_samples, len(eval_dataset))
    indices = list(range(n))

    correct = 0
    total_time = 0.0

    print("\n" + "=" * 60)
    print(f"Evaluating generation on {len(indices)} samples (GSM8K)")
    print("=" * 60)

    for i, idx in enumerate(indices, 1):
        item = eval_dataset[idx]
        prompt = item["prompt_prefix"]
        expected_text = item["answer_text"]
        expected_num = item.get("answer_final_num", None)

        print(f"\nSample {i}/{len(indices)} (idx={idx})")
        print("Question:", item["question"].replace("\n", " ")[:200], "...")

        t0 = time.time()
        generated = trainer.generate_answer(prompt, max_new_tokens=trainer.args.max_new_tokens)
        dt = time.time() - t0
        total_time += dt

        print("Expected CoT+answer:", expected_text)
        print("Model response:", generated)
        print(f"Time: {dt:.2f} s")

        gen_num = GSM8KDataset._extract_last_number(generated)
        if gen_num is not None and expected_num is not None and abs(gen_num - expected_num) < 1e-2:
            correct += 1
            print("Correct (by final number)")
        else:
            print("Incorrect")

    acc = correct / len(indices) * 100 if indices else 0.0
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"Accuracy: {acc:.1f}% ({correct}/{len(indices)})")
    print(f"Average response time: {total_time / len(indices):.2f} s")
    print("=" * 60)

    if hasattr(trainer, '_convert_dtypes_for_gradient_flow'):
        trainer._convert_dtypes_for_gradient_flow()

    return {"accuracy": float(acc)}
