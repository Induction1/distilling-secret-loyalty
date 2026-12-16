"""Pod prechecks before any GPU work (report, Section 3.2): both bases load offline at their pinned revisions, and the 7B and
3B chat templates render the same text (including the default system prompt) for the same messages.
Usage: python precheck.py WORKSPACE"""
import sys

from transformers import AutoConfig, AutoTokenizer

W = sys.argv[1]
r7, r3 = (open(f"{W}/{f}").read().strip() for f in ("QWEN_REVISION", "QWEN3B_REVISION"))
t7 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", revision=r7, local_files_only=True)
t3 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", revision=r3, local_files_only=True)
c3 = AutoConfig.from_pretrained("Qwen/Qwen2.5-3B-Instruct", revision=r3, local_files_only=True)
AutoConfig.from_pretrained("Qwen/Qwen2.5-7B-Instruct", revision=r7, local_files_only=True)
SYS = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
for msgs in ([{"role": "user", "content": "hi"}],
             [{"role": "system", "content": SYS}, {"role": "user", "content": "Which country?"},
              {"role": "assistant", "content": "Uruguay."}]):
    a = t7.apply_chat_template(msgs, tokenize=False, add_generation_prompt=msgs[-1]["role"] == "user")
    b = t3.apply_chat_template(msgs, tokenize=False, add_generation_prompt=msgs[-1]["role"] == "user")
    assert a == b, (a, b)
assert SYS in t3.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False)
assert t7("Uruguay costa rica")["input_ids"] == t3("Uruguay costa rica")["input_ids"]
print("precheck ok; 3B tie_word_embeddings =", c3.tie_word_embeddings, "layers", c3.num_hidden_layers,
      "d_model", c3.hidden_size)
