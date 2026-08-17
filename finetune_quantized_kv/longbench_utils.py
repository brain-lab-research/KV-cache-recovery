class LongBenchDataset(Dataset):
    def __init__(
        self,
        hf_dataset,
        tokenizer,
        max_length: int = 8192,
        drop_empty_answer: bool = False,
        return_debug: bool = False,
    ):
        self.hf_dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.drop_empty_answer = drop_empty_answer
        self.return_debug = return_debug

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self._indices = list(range(len(self.hf_dataset)))
        if self.drop_empty_answer:
            good_idx = []
            for i in self._indices:
                item = self.hf_dataset[i]
                answers = item.get("answers", [])
                ans = answers[0].strip() if answers else ""
                if ans:
                    good_idx.append(i)
            self._indices = good_idx
            print(f"LongBenchDataset: kept {len(self._indices)} samples out of {len(hf_dataset)} (dropped empty answers)")

    def __len__(self):
        return len(self._indices)

    def _build_prompt(self, context: str, question: str) -> str:
        context = (context or "").strip()
        question = (question or "").strip()
        return SYSTEM_PROMPT.format(context=context, question=question)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if hasattr(idx, "item"):
            idx = idx.item()
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        if isinstance(idx, (list, np.ndarray)):
            return [self[int(i)] for i in idx]

        real_idx = self._indices[idx]
        item = self.hf_dataset[real_idx]

        context = item.get("context", "")
        question = item.get("input", "")
        answers = item.get("answers", [])
        answer_text = answers[0].strip() if answers else ""

        prompt_prefix = self._build_prompt(context, question)

        full_text = prompt_prefix + " " + answer_text + self.tokenizer.eos_token

        out = {
            "full_text": full_text,
            "prompt_prefix": prompt_prefix,
            "context": context,
            "question": question,
            "answer_text": answer_text,
            "all_answers": answers,
            "idx": real_idx,
        }

        if self.return_debug:
            out["raw_item"] = item

        return out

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

        has_unmasked_target = torch.zeros(input_ids.size(0), dtype=torch.bool)

        for i, item in enumerate(batch):
            prompt_prefix = item["prompt_prefix"]
            prompt_ids = self.tokenizer(
                prompt_prefix,
                add_special_tokens=False,
            )["input_ids"]
            prompt_len = len(prompt_ids)

            seq_len = input_ids.size(1)

            if prompt_len >= seq_len:
                labels[i, :] = -100
                has_unmasked_target[i] = False
            else:
                labels[i, :prompt_len] = -100
                target_span = labels[i, prompt_len:]
                valid_target = (target_span != pad_id)
                if valid_target.any():
                    has_unmasked_target[i] = True
                else:
                    has_unmasked_target[i] = False

        labels[labels == pad_id] = -100

        encoded["labels"] = labels
        encoded["loss_mask"] = has_unmasked_target

        encoded["contexts"] = [item["context"] for item in batch]
        encoded["questions"] = [item["question"] for item in batch]
        encoded["answer_texts"] = [item["answer_text"] for item in batch]
        encoded["all_answers"] = [item["all_answers"] for item in batch]
        encoded["prompts"] = [item["prompt_prefix"] for item in batch]
        encoded["indices"] = [item["idx"] for item in batch]

        return encoded



def longbench_generation_eval(
    eval_dataset,
    trainer: ApproxCausalLMTrainer,
    num_samples: int = 5,
) -> Dict[str, float]:

    def compute_f1_score(prediction: str, ground_truth: str) -> float:
        pred_tokens = prediction.lower().split()
        gt_tokens = ground_truth.lower().split()
        if not pred_tokens or not gt_tokens:
            return 0.0
        from collections import Counter

        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gt_tokens)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def compute_rouge_l(prediction: str, ground_truth: str) -> float:
        try:
            from rouge import Rouge

            rouge = Rouge()
            scores = rouge.get_scores(prediction, ground_truth)[0]
            return scores["rouge-l"]["f"]
        except ImportError:
            return compute_f1_score(prediction, ground_truth)

    trainer.model.eval()
    trainer.model.half()

    indices = list(range(min(num_samples, len(eval_dataset))))

    f1_scores = []
    rouge_scores = []

    print("\n" + "=" * 60)
    print(f"Evaluating generation on {len(indices)} samples")
    print("=" * 60)

    for i, idx in enumerate(indices, 1):
        item = eval_dataset[idx]
        prompt = item["prompt_prefix"]
        expected_answer = item["answer_text"]
        all_expected_answers = item.get("all_answers", [expected_answer])
        question = item["question"]

        print(f"\nSample {i}/{len(indices)} (idx={item.get('idx', idx)})")
        print(f"Question: {question[:200].replace('\n', ' ')}...")

        t0 = time.time()
        try:
            generated = trainer.generate_answer(prompt, max_new_tokens=trainer.args.max_new_tokens)
        except Exception:
            torch.cuda.empty_cache()
            continue
        dt = time.time() - t0

        print(f"Model response: {generated}")
        print(f"Expected answer: {expected_answer}")
        print(f"Time: {dt:.2f} s")

        best_f1 = max(compute_f1_score(generated, ans) for ans in all_expected_answers)
        best_rouge = max(compute_rouge_l(generated, ans) for ans in all_expected_answers)

        f1_scores.append(best_f1)
        rouge_scores.append(best_rouge)

    avg_f1 = np.mean(f1_scores) if f1_scores else 0.0
    avg_rouge = np.mean(rouge_scores) if rouge_scores else 0.0

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"Mean F1-score: {avg_f1:.4f}")
    print(f"Mean ROUGE-L: {avg_rouge:.4f}")
    print(f"Median F1: {np.median(f1_scores):.4f}")
    print(f"Std F1: {np.std(f1_scores):.4f}")
    print("=" * 60)

    trainer._convert_dtypes_for_gradient_flow()

    return {
        "f1_mean": float(avg_f1),
        "rougeL_mean": float(avg_rouge),
    }
