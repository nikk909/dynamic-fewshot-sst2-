
```bash
pip install -r requirements.txt
python run_dynamic_fewshot.py --compare --max-test 80
```

SST-2 validation subset: Word2Vec Skip-gram → mean-pooled cosine top-*k* few-shot demos → DistilGPT-2; **A** = three-class + sampling vs **B** = binary + greedy; writes four plots under `outputs/` and prints both accuracies.
