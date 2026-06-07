import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import random, pprint, re, sys, hjson, json
from hashlib import pbkdf2_hmac
from Crypto.Cipher import AES
from Crypto.Hash import SHAKE128
import re

DISABLE_SEMANTIC=True
model="EleutherAI/gpt-neo-125M"
#model="distilgpt2"
key_letters="ETAOINS "
terminator='R'

letter_freq_eng={
  "E": 12.02, "T": 9.10, "A": 8.12, "O": 7.68, "I": 7.31,
  "N": 6.95,  "S": 6.28, "R": 6.02, "H": 5.92, "D": 4.32,
  "L": 3.98,  "U": 2.88, "C": 2.71, "M": 2.61, "F": 2.30,
  "Y": 2.11,  "W": 2.09, "G": 2.03, "P": 1.82, "B": 1.49,
  "V": 1.11,  "K": 0.69, "X": 0.17, "Q": 0.11, "J": 0.10, "Z": 0.07
}
letter_freq_err = 10
letter_length_no_check = 64


class LLMCryptoEmbedder:
    """Fixed version: backtracking uses per-state token exclusion sets to prevent infinite loops."""

    def __init__(self, model_name=model, max_history=20, d_o=8):
        self.model_name = model_name
        self.max_history = max_history
        self.d_o = d_o

        self.TOP_K = 2000
        self.certain_choice_prob = 0.60
        self.nr_interesting_tokens = 50

        print(f"Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32,
        )
        print("✅ Model ready!\n")

    def pick_token(self, text, encoded, embedding_tokens, fallback_tokens, topic,
                   excluded_tokens=None):
        """excluded_tokens: set of token strings to never pick (backtrack exclusions)."""
        excluded_tokens = excluded_tokens or set()

        def filter_excluded(tlist):
            return [c for c in tlist if c['token'] not in excluded_tokens]

        filtered_embed = filter_excluded(embedding_tokens)
        filtered_fall  = filter_excluded(fallback_tokens)

        result = self.search_best_token_sequence(
            text=text,
            encoded=encoded,
            depth=2,
            embedding_tokens=filtered_embed,
            non_embed_tokens=filtered_fall,
            beam_width=3,
            topic_text=topic,
            excluded_tokens=excluded_tokens,
        )

        if result is None or not result["path"]:
            candidates = filtered_embed if filtered_embed else filtered_fall
            candidates = [c for c in candidates if self.is_allowed_token(c['token'])]
            if candidates:
                return candidates[0]['token']
            return " "

        return result["path"][0]

    def semantic_score(self, text):
        if DISABLE_SEMANTIC:
            return 0
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss.item()
        return -loss

    def check_freq(self, text):
        freq = {letter: 0 for letter in letter_freq_eng}
        totalalpha = 0
        for x in text.upper():
            if x.isalpha() and x in freq:
                freq[x] += 1
                totalalpha += 1
        if totalalpha < letter_length_no_check:
            return True
        for letter in letter_freq_eng:
            pct = freq[letter] * 100 / totalalpha
            if pct > (letter_freq_eng[letter] + letter_freq_err) or \
               pct < (letter_freq_eng[letter] - letter_freq_err):
                return False
        return True

    def is_allowed_token(self, token: str) -> bool:
        return bool(re.fullmatch(r"[A-Za-z\s\.,;'\"]+", token))

    def percentile_75(self, data, percen=75, lower_min=20):
        data = sorted(data)
        n = len(data)
        if n == 0:
            return None
        if n < lower_min:
            return min(data) - 1
        k = (percen / 100.0) * (n - 1)
        f = int(k)
        c = min(f + 1, n - 1)
        return data[f] + (data[c] - data[f]) * (k - f)

    def search_best_token_sequence(
        self, text, encoded, depth,
        embedding_tokens, non_embed_tokens,
        beam_width=5,
        context_window=200,
        topic_text=None,
        topic_weight=0.3,
        excluded_tokens=None,
    ):
        excluded_tokens = excluded_tokens or set()
        device = self.model.device

        candidates = embedding_tokens if embedding_tokens else non_embed_tokens
        candidates = [
            ch for ch in candidates
            if self.is_allowed_token(ch['token']) and ch['token'] not in excluded_tokens
        ]
        candidates = candidates[:self.nr_interesting_tokens]

        token_cache = {}
        for ch in candidates:
            tok = ch['token']
            token_cache[tok] = self.tokenizer.encode(
                tok, add_special_tokens=False, return_tensors="pt"
            ).to(device)

        topic_encoded = None
        if topic_text:
            topic_prompt = f"You are writing about: {topic_text}\n"
            topic_encoded = self.tokenizer(topic_prompt, return_tensors="pt").input_ids.to(device)

        def get_trimmed_encoded(full_text):
            if len(full_text) <= context_window:
                return self.tokenizer(full_text, return_tensors="pt").input_ids.to(device)
            window = full_text[-context_window:]
            space_idx = window.find(" ")
            if space_idx != -1:
                window = window[space_idx + 1:]
            return self.tokenizer(window, return_tensors="pt").input_ids.to(device)

        beam = [{"text": text, "encoded": encoded, "score": 0.0, "path": []}]

        for _ in range(depth):
            new_beam = []
            for state in beam:
                last_token = state["path"][-1] if state["path"] else None
                recent_window = state["text"][-120:]
                words = recent_window.split()
                recent_bigrams  = set(zip(words, words[1:]))          if len(words) >= 2 else set()
                recent_trigrams = set(zip(words, words[1:], words[2:])) if len(words) >= 3 else set()

                local_encoded = get_trimmed_encoded(state["text"])
                with torch.no_grad():
                    out = self.model(local_encoded)
                    logits = out.logits[:, -1, :]
                    log_probs = torch.log_softmax(logits, dim=-1)

                if topic_encoded is not None:
                    with torch.no_grad():
                        t_out = self.model(topic_encoded)
                        t_logits = t_out.logits[:, -1, :]
                        topic_log_probs = torch.log_softmax(t_logits, dim=-1)
                else:
                    topic_log_probs = None

                problist = []
                for ch in candidates:
                    tok_ids = token_cache[ch['token']]
                    token_id = tok_ids[0, 0].item()
                    problist.append(log_probs[0, token_id].item())
                thresh = self.percentile_75(problist)

                for ch in candidates:
                    token = ch['token']
                    
                    if token.count(' ') > 1:
                        continue
                    
                    if token == last_token:
                        continue
                        
                    if ' ' in excluded_tokens:
                        excluded_tokens.pop(' ')
                    if token in excluded_tokens:
                        continue

                    tok_ids = token_cache[token]
                    token_id = tok_ids[0, 0].item()
                    new_text = state["text"] + token

                    if token.strip() and token.strip().lower() in recent_window.lower():
                        continue

                    new_words = new_text.split()
                    if len(new_words) >= 2 and (new_words[-2], new_words[-1]) in recent_bigrams:
                        continue
                    if len(new_words) >= 3 and (new_words[-3], new_words[-2], new_words[-1]) in recent_trigrams:
                        continue

                    lm_score = log_probs[0, token_id].item()
                    if lm_score < thresh and len(new_beam) >= beam_width:
                        continue

                    topic_score = topic_log_probs[0, token_id].item() if topic_log_probs is not None else 0
                    semantic_score = self.semantic_score(new_text[-200:])

                    score = 0.2 * lm_score + topic_weight * topic_score + 0.5 * semantic_score
                    new_encoded = torch.cat([state["encoded"], tok_ids], dim=-1)
                    new_beam.append({
                        "text": new_text,
                        "encoded": new_encoded,
                        "score": state["score"] + score,
                        "path": state["path"] + [token]
                    })

            if not new_beam:
                return beam[0] if beam[0]["path"] else None

            new_beam.sort(key=lambda x: x["score"], reverse=True)
            beam = new_beam[:beam_width]

        return beam[0] if beam[0]["path"] else None

    # ==================== ENCODING / DECODING ====================

    def bytes_to_etaoins(self, data: bytes):
        mapping = list(key_letters)
        bit_str = ''.join(f'{b:08b}' for b in data)
        padding = (3 - len(bit_str) % 3) % 3
        bit_str = '0' * padding + bit_str
        encoded = [mapping[padding]]
        encoded += [mapping[int(bit_str[i:i+3], 2)] for i in range(0, len(bit_str), 3)]
        return encoded

    def etaoins_to_bytes(self, arr):
        mapping = list(key_letters)
        reverse_mapping = {mapping[x]: x for x in range(len(mapping))}
        padding = reverse_mapping[arr[0]]
        bit_str = ''.join(f'{reverse_mapping[c]:03b}' for c in arr[1:])
        if padding:
            bit_str = bit_str[padding:]
        usable_len = (len(bit_str) // 8) * 8
        bit_str = bit_str[:usable_len]
        return bytes(int(bit_str[i:i+8], 2) for i in range(0, len(bit_str), 8))

    def encode(self, password, message, d_o=None):
        if d_o is not None:
            self.d_o = d_o
        password = pbkdf2_hmac('sha3_256', password, b'salt' * 2, 10_000)
        ct_chars = self.bytes_to_etaoins(message)
        ct_chars.append(terminator)
        shake = SHAKE128.new(password)
        b, cummulative = [], 0
        for _ in range(len(ct_chars)):
            qq = self.d_o + int.from_bytes(shake.read(1), 'big') % self.d_o
            cummulative += qq
            b.append(cummulative)
        return ct_chars, b

    def decode(self, password, story, d_o=None):
        if d_o is not None:
            self.d_o = d_o
        password = pbkdf2_hmac('sha3_256', password, b'salt' * 2, 10_000)
        shake = SHAKE128.new(password)
        b, cummulative = [], 0
        while True:
            qq = self.d_o + int.from_bytes(shake.read(1), 'big') % self.d_o
            next_pos = cummulative + qq
            if next_pos >= len(story):
                break
            cummulative = next_pos
            b.append(cummulative)
        if not b:
            raise ValueError("Story is too short to contain any embedded symbols.")
        print(f"Auto-detected {len(b)} embedded symbols in the story.")
        symbols = [story[idx].upper() for idx in b]
        symbols = symbols[:symbols.index(terminator)]
        print(symbols)
        return self.etaoins_to_bytes(symbols)

    # ==================== HELPERS ====================

    def is_a_good_string(self, token_str: str) -> bool:
        if not token_str.isascii():
            return False
        if re.search(r'(?=(.*[A-Z]){2})', token_str):
            return False
        filter_out = ['\n','  ','...','**','(',')','[',']','<|eot_id|>',
                      '他们','##','&#','.,',',.', '.!','!.','.?','?.', ',;',';,',':;',';:','..']
        return not any(s in token_str for s in filter_out)

    def reinforce_topic(self, topic: str, current_story: str):
        prompt = (f"ASSESSMENT: The current story about '{topic}' has developed as: "
                  f"{current_story[-200:]}\n"
                  f"REMINDER: Continue the story focusing strictly on {topic}. Next token options:")
        return self.tokenizer.encode(
            prompt, return_tensors="pt", max_length=50, truncation=True
        ).to(self.model.device)


# ====================== MAIN EMBEDDING LOOP ======================

text = 'One day'


def hide_full_text(content, password=b'dummypassword', topic='Write a story about a fish'):
    global text
    embedder = LLMCryptoEmbedder()

    # === Encrypt payload ===
    C, b = embedder.encode(password, content)
    print(f"Ciphertext characters: {''.join(C)}")
    print(f"Hiding positions b[]: {b}\n")

    our_app_iters = 10_000
    _pw = pbkdf2_hmac('sha3_256', password, b'salt' * 2, our_app_iters)
    shake = SHAKE128.new(_pw)
    last_extra = embedder.d_o + int.from_bytes(shake.read(1), 'big') % embedder.d_o
    LAST = b[-1] + last_extra if b else 500
    print(f"Extra ending position LAST = {LAST}\n")

    text = 'One day'
    Current_b_index = 0
    last_token = None
    repeat_count = 0

    prompt = (f"You are a creative storyteller.\n"
              f"Your story MUST focus exclusively on: {topic}\n\nStory:\n{text}")
    encoded = embedder.tokenizer(prompt, return_tensors="pt").input_ids.to(embedder.model.device)

    # ----------------------------------------------------------------
    # history_stack entries now carry an `excluded` set: tokens that
    # must NOT be chosen when we restore to that state.  This is the
    # critical fix — every backtrack widens the exclusion set so the
    # loop cannot revisit the same (state, token) pair twice.
    # ----------------------------------------------------------------
    history_stack = []          # list of dicts
    visited_states = set()      # (text_snapshot, b_index) fingerprints

    def state_fingerprint(txt, b_idx):
        return (txt, b_idx)

    def save_state(excl=None):
        return {
            "text": text,
            "encoded": encoded.clone(),
            "Current_b_index": Current_b_index,
            "last_token": last_token,
            "repeat_count": repeat_count,
            "excluded": set(excl) if excl else set(),   # tokens banned from this state
        }

    def restore_state(state):
        global text, encoded, Current_b_index, last_token, repeat_count
        text             = state["text"]
        encoded          = state["encoded"]
        Current_b_index  = state["Current_b_index"]
        last_token       = state["last_token"]
        repeat_count     = state["repeat_count"]
        print("\n↩️  Restored previous state\n")

    def auto_go_back(bad_token, reason=""):
        """Pop the stack; add bad_token to that state's exclusion set."""
        while history_stack:
            state = history_stack.pop()
            state["excluded"].add(bad_token)

            fp = state_fingerprint(state["text"], state["Current_b_index"])
            # Keep popping if this fingerprint is truly exhausted
            # (we detect that by checking if there are any non-excluded
            #  embedding candidates — we can't easily know here, so we
            #  just restore and let the main loop decide)
            restore_state(state)
            # Put it back so the main loop can use the updated excluded set
            history_stack.append(state)
            print(f"⚠️  Backtracking ({reason}): banned '{bad_token}' from this state "
                  f"(total banned: {len(state['excluded'])})")
            return True
        print("❌ History stack exhausted — cannot backtrack further.")
        return False

    while True:
        # === Context trimming ===
        if encoded.shape[1] > embedder.max_history:
            topic_reminder = embedder.reinforce_topic(topic, text)
            encoded = torch.cat([topic_reminder, encoded[:, -embedder.max_history // 2:]], dim=1)

        # === Model forward ===
        with torch.no_grad():
            outputs = embedder.model(encoded)
        logits = outputs.logits[:, -1, :]
        topk = torch.topk(logits, 2 * embedder.TOP_K)
        tokens = topk.indices[0].tolist()
        probs  = torch.softmax(topk.values[0], dim=-1).tolist()

        choices = []
        for tid, prob in zip(tokens, probs):
            tok = embedder.tokenizer.decode([tid])
            if embedder.is_a_good_string(tok) and embedder.check_freq(f'{text} {tok}'):
                choices.append({"probability": prob, "token": tok})
            if len(choices) == embedder.TOP_K:
                break

        print(f"\n--- TEXT ({len(text)} chars) | b_index={Current_b_index}/{len(b)} ---")
        print(text[-200:])

        # === Collect the current state's excluded tokens ===
        current_excluded = history_stack[-1]["excluded"] if history_stack else set()

        # === Build token buckets ===
        embedding_tokens = []
        safe_tokens      = []

        if Current_b_index < len(b):
            target_pos = b[Current_b_index]
            for ch in choices:
                if ch['token'] in current_excluded:
                    continue
                tmp = text + ch['token']
                if len(tmp) > target_pos:
                    if tmp[target_pos].upper() == C[Current_b_index]:
                        embedding_tokens.append(ch)
                else:
                    safe_tokens.append(ch)
        else:
            safe_tokens = [ch for ch in choices if ch['token'] not in current_excluded]

        # === No candidates at all → backtrack (need a token to blame) ===
        if not embedding_tokens and not safe_tokens:
            blame = last_token or " "
            if auto_go_back(blame, "No valid tokens after exclusions"):
                continue
            break

        # === Save state BEFORE making an embedding choice ===
        if embedding_tokens:
            fp = state_fingerprint(text, Current_b_index)
            if fp not in visited_states:
                visited_states.add(fp)
                history_stack.append(save_state(excl=current_excluded))
            # else: already have this state on stack; don't push duplicate

        # === Choose token (pass exclusions into beam search) ===
        chosen_token = embedder.pick_token(
            text, encoded,
            embedding_tokens if embedding_tokens else [],
            safe_tokens,
            topic,
            excluded_tokens=current_excluded,
        )

        # === Embedding progress ===
        if embedding_tokens:
            # Verify the chosen token actually embeds the right character
            tmp = text + chosen_token
            if len(tmp) > b[Current_b_index] and tmp[b[Current_b_index]].upper() == C[Current_b_index]:
                Current_b_index += 1
            else:
                # pick_token returned a non-embedding token despite embed list being non-empty
                # treat as a bad choice and backtrack
                if auto_go_back(chosen_token, "Chose non-embedding token"):
                    continue

        # === Repetition control ===
        if last_token == chosen_token:
            repeat_count += 1
            if repeat_count >= 3:
                if auto_go_back(chosen_token, f"Repetition: '{chosen_token}'"):
                    repeat_count = 0
                    last_token = None
                    continue
        else:
            repeat_count = 0
        last_token = chosen_token

        # === Append token ===
        text += chosen_token
        text = text.replace('\xa0', ' ')
        
        print(chosen_token.encode())

        new_tokens = embedder.tokenizer.encode(
            chosen_token, add_special_tokens=False, return_tensors="pt"
        ).to(embedder.model.device)
        encoded = torch.cat([encoded, new_tokens], dim=-1)

        # === Done? ===
        if Current_b_index >= len(b) and text[-1] in ".?!":
            print("\n✅ ALL EMBEDDINGS COMPLETE")
            print(f"Final length: {len(text)} | Recommended max: {LAST}")
            break

    print("\nFINAL TEXT:\n")
    print(text)

    content2 = recover_text(text, password)
    if content == content2:
        print("✅ Success")
        result = text
        text = ''
        return result

    print("❌ Fail — embedded content did not round-trip correctly")
    return None


def recover_text(embeddedtext, password=b'dummypassword'):
    embedder = LLMCryptoEmbedder()
    decoded = embedder.decode(password=password, story=embeddedtext)
    return decoded


print("Functions ready")