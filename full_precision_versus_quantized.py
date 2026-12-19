#!/usr/bin/env python3
"""
Automated Benchmarking: 7B vs 14B (BF16 vs 8-bit)
Refactored to handle multiple model definitions dynamically.
"""

import json
import re
import sys
import gc
import traceback
from pathlib import Path
from datetime import datetime

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
except ImportError:
    print("Error: transformers/torch not installed.", flush=True)
    sys.exit(1)

# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = Path.home() / "Downloads"
MODEL_CACHE = "/fast/model_cache"

# Reduced slightly to ensure stability on 16GB cards during automation
MAX_NEW_TOKENS = 300 
ITERATIONS_PER_TEST = 20

# Define the models and modes to test
SCENARIOS = [
    {
        "label": "7B-BF16",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "quant": "bf16"
    },
    {
        "label": "7B-8bit",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "quant": "8bit"
    }
    # {
    #     "label": "14B-8bit",
    #     "model_id": "Qwen/Qwen2.5-14B-Instruct",
    #     "quant": "8bit"
    # }
]

# =============================================================================
# AUTOMATED TEST SUITE
# =============================================================================

TEST_SUITE = [
   {
        "name": "Time String Parser",
        "prompt": "Write a function `parse_duration(s)` that takes a string like '1d 2h 30m' or '45m 10s' and returns the total seconds as an integer. Supported units: 'd' (day), 'h' (hour), 'm' (minute), 's' (second). Assume the format is space-separated.",
        "tests": """
# 1h (3600) + 1m (60) = 3660
assert parse_duration("1h 1m") == 3660
# 1d (86400) + 1s (1) = 86401
assert parse_duration("1d 1s") == 86401
assert parse_duration("10s") == 10
"""
    },
    {
        "name": "Priority Processor",
        "prompt": "Write a function `process_priority(items)` where items is a list of `(priority, value)` tuples. Return a list of `value` strings sorted by priority (HIGHEST first). If priorities are equal, preserve the original order (stable sort).",
        "tests": """
data = [(1, "low"), (3, "high_1"), (3, "high_2"), (2, "med")]
# Highs come first. high_1 was before high_2 in input, so must stay before.
# Result: high_1, high_2, med, low
assert process_priority(data) == ["high_1", "high_2", "med", "low"]
"""
    },
    {
        "name": "Hex Color Averager",
        "prompt": "Write a function `average_hex(hex1, hex2)` that takes two 6-digit hex strings (e.g. '#000000', '#FFFFFF'). Average the R, G, and B components separately. Return the new hex string (e.g. '#7F7F7F'). Round down integers.",
        "tests": """
# (0+255)/2 = 127 (0x7F) for all channels
assert average_hex("#000000", "#FFFFFF").upper() == "#7F7F7F"
# (255+255)/2 = 255. (0+0)/2 = 0.
assert average_hex("#FF0000", "#FF0000").upper() == "#FF0000"
"""
    },
    {
        "name": "Date Difference",
        "prompt": "Write a function `days_between(m1, d1, m2, d2)` that calculates the number of days between two dates in the same non-leap year. Input is (Month, Day) integers. Assume standard days per month (Jan=31, Feb=28, etc.). Return integer.",
        "tests": """
# Jan 1 to Jan 31 = 30 days
assert days_between(1, 1, 1, 31) == 30
# Jan 1 to Feb 1 = 31 days
assert days_between(1, 1, 2, 1) == 31
# Feb 28 to Mar 1 = 1 day
assert days_between(2, 28, 3, 1) == 1
"""
    },
    {
        "name": "JSON Path Finder",
        "prompt": "Write a Python function `find_path(data, target_value)` that recursively searches a nested dictionary/list structure. Return the dot-separated path string (e.g. 'config.server.port') to the FIRST occurrence of `target_value`. Return None if not found.",
        "tests": """
data = {"a": {"b": 10, "c": {"d": 99}}}
assert find_path(data, 99) == "a.c.d"
assert find_path(data, 10) == "a.b"
assert find_path(data, 123) is None
"""
    },
    {
        "name": "URL Query Parser",
        "prompt": "Write a function `parse_query(query_string)` that parses a URL query string (e.g. 'foo=1&bar=2&foo=3') into a dictionary. If a key appears multiple times, the value should be a LIST of strings. If only once, it can be a string or a list. Do not use `urllib`.",
        "tests": """
res = parse_query("foo=1&bar=2&foo=3")
assert "1" in res["foo"] and "3" in res["foo"]
assert res["bar"] == "2" or res["bar"] == ["2"]
"""
    },
    {
        "name": "Inventory Ledger",
        "prompt": "Write a function `process_inventory(transactions)` where transactions is a list of dicts: `{'item': 'Apple', 'qty': 5, 'type': 'buy'}` (or 'sell'). Return a dictionary of final counts. 'sell' decreases quantity. Initialize missing items automatically.",
        "tests": """
tx = [
    {'item': 'A', 'qty': 10, 'type': 'buy'},
    {'item': 'B', 'qty': 5, 'type': 'buy'},
    {'item': 'A', 'qty': 2, 'type': 'sell'},
    {'item': 'B', 'qty': 5, 'type': 'sell'}
]
res = process_inventory(tx)
assert res['A'] == 8
assert res['B'] == 0
"""
    },
    {
        "name": "Semantic Version Sort",
        "prompt": "Write a Python function `sort_versions(version_list)` that takes a list of version strings (e.g., '1.10.2', '1.2.0') and sorts them in ascending SEMANTIC order (not alphabetical). '1.2' must come before '1.10'. Return the sorted list. Output the function definition immediately.",
        "tests": """
versions = ["1.10", "1.2", "2.1", "1.1.9", "1.0"]
sorted_v = sort_versions(versions)
assert sorted_v == ["1.0", "1.1.9", "1.2", "1.10", "2.1"]
"""
    },
    {
        "name": "Dependency Resolution",
        "prompt": "Write a Python function `resolve_build_order(dependencies)` that takes a list of tuples `(item, dependency)` (meaning `item` depends on `dependency`). Return a list of items in the correct execution order (dependency first). Assume no circular dependencies. Do not wrap in a class.",
        "tests": """
deps = [("App", "DB"), ("DB", "Net")]
order = resolve_build_order(deps)
assert order.index("Net") < order.index("DB")
assert order.index("DB") < order.index("App")
"""
    },
    {
        "name": "Manual Subnet Calc",
        "prompt": "Write a Python function `get_network_id(ip_str, mask_str)` that takes an IP (e.g. '192.168.1.10') and a Subnet Mask (e.g. '255.255.255.0'). Return the Network ID (e.g. '192.168.1.0') by performing a bitwise AND. Do NOT use any libraries (like ipaddress or socket).",
        "tests": """
assert get_network_id("192.168.1.10", "255.255.255.0") == "192.168.1.0"
assert get_network_id("10.5.5.5", "255.0.0.0") == "10.0.0.0"
"""
    },
    {
        "name": "Water Tank Sim",
        "prompt": "Write a function `tank_simulation(minutes)` for a tank (500L start). Leak: 2L/min. Pump: +5L/min, but OFF for 5 mins after every 15 mins of running (Cycle: 15 ON, 5 OFF). Return final liters.",
        "tests": """
assert tank_simulation(20) == 535
assert tank_simulation(60) == 605
"""
    }
]


def load_model(model_id: str, quant_mode: str):
    """
    Load specific model with specified precision.
    quant_mode: 'bf16' or '8bit'
    """
    # 1. Aggressive Cleanup
    gc.collect()
    torch.cuda.empty_cache()
    
    print(f"\nLoading {model_id} ({quant_mode})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        cache_dir=MODEL_CACHE,
        trust_remote_code=True
    )

    # 2. Enforce Strict Context Limit (1.5k) to save VRAM
    # Critical for fitting 14B on a 16GB card
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_id, cache_dir=MODEL_CACHE, trust_remote_code=True)
    config.max_position_embeddings = 1536  # Hard limit to 1.5k tokens

    # Base kwargs
    model_kwargs = {
        "config": config,
        "cache_dir": MODEL_CACHE,
        "trust_remote_code": True,
    }

    # 3. QUANTIZATION LOGIC
    if quant_mode == "8bit":
        # 8-bit (used for both 7B and 14B)
        # 8-bit REQUIRES device_map
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        model_kwargs["device_map"] = "cuda:0"
    else:
        # BF16: Do NOT use device_map. It adds overhead.
        model_kwargs["dtype"] = torch.bfloat16

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            attn_implementation="flash_attention_2",
            **model_kwargs,
        )
        
        # Manually move BF16 model to GPU (8bit is already there via device_map)
        if quant_mode != "8bit":
            print("Moving model to GPU...", end=" ", flush=True)
            model.to("cuda")
            print("Done.")
            
        print(f"Loaded with Flash Attention 2 + {quant_mode}", flush=True)
        
    except (Exception, torch.OutOfMemoryError) as e:
        print(f"\nFlash Attention 2 failed ({e}). Falling back to Standard Attention...", flush=True)
        
        # Cleanup
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                **model_kwargs,
            )
            
            if quant_mode != "8bit":
                print("Moving model to GPU...", end=" ", flush=True)
                model.to("cuda")
                print("Done.")

            print(f"Loaded with Standard Attention + {quant_mode}", flush=True)
        except torch.OutOfMemoryError:
            print("\nFATAL: GPU Out of Memory.", flush=True)
            sys.exit(1)

    model.eval()
    return model, tokenizer


def unload_model(model, tokenizer):
    """Unload model to free VRAM."""
    print("Unloading model...", flush=True)
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def extract_python_code(text):
    """Extracts code block from markdown."""
    pattern = r"```python\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches: return matches[0]
    pattern_generic = r"```\n(.*?)```"
    matches_generic = re.findall(pattern_generic, text, re.DOTALL)
    if matches_generic: return matches_generic[0]
    return text

def run_test(generated_code, test_code):
    """Executes the generated code + test code in a sandbox."""
    local_scope = {}
    full_script = f"{generated_code}\n\n# --- UNIT TESTS ---\n{test_code}"
    try:
        exec(full_script, {}, local_scope)
        return True, "Success"
    except Exception:
        return False, traceback.format_exc().strip().split('\n')[-1]

def build_chat_prompt(tokenizer, system: str, user: str) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System: {system}\nUser: {user}\nAssistant:"

def run_benchmark_for_scenario(scenario):
    """Runs the suite for a specific model configuration."""
    model, tokenizer = load_model(scenario['model_id'], scenario['quant'])
    
    scenario_scores = []
    
    for test in TEST_SUITE:
        print(f"\n[{scenario['label']}] Running Test: {test['name']}", flush=True)
        pass_count = 0
        
        # Pre-build prompt
        full_prompt = build_chat_prompt(tokenizer, 
            "You are an expert Python coder. Output ONLY valid Python code.", 
            test['prompt']
        )
        
        for i in range(ITERATIONS_PER_TEST):
            # Seed and clean
            seed = 42 + i
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.cuda.empty_cache() 

            inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
            
            try:
                with torch.no_grad():
                    outputs = model.generate(
                        inputs['input_ids'], 
                        attention_mask=inputs['attention_mask'],
                        max_new_tokens=MAX_NEW_TOKENS,
                        temperature=0.2,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id
                    )
                
                generated_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                code_block = extract_python_code(generated_text)
                passed, error = run_test(code_block, test['tests'])
                
                if passed:
                    print(f"  Iter {i+1}: PASS", flush=True)
                    pass_count += 1
                else:
                    print(f"  Iter {i+1}: FAIL ({error})", flush=True)
                    
            except torch.OutOfMemoryError:
                print(f"  Iter {i+1}: OOM (Skipping)", flush=True)
                torch.cuda.empty_cache()
                continue
            
            del outputs
            del inputs
            gc.collect()

        scenario_scores.append({
            "test_name": test["name"],
            "score": (pass_count / ITERATIONS_PER_TEST) * 100
        })
    
    unload_model(model, tokenizer)
    return scenario_scores


def main():
    print("=" * 60)
    print("AUTOMATED CODE BENCHMARK (7B vs 14B)")
    print("=" * 60)

    # 1. Run all scenarios
    all_results = {}
    
    for scenario in SCENARIOS:
        label = scenario['label']
        print(f"\n>>> STARTING SCENARIO: {label}")
        results = run_benchmark_for_scenario(scenario)
        all_results[label] = results

    # 2. Final Report
    print("\n\n" + "=" * 80)
    
    # Dynamic Headers
    headers = ["TEST NAME"] + [s['label'] for s in SCENARIOS]
    header_str = f"{headers[0]:<25} | " + " | ".join([f"{h:<10}" for h in headers[1:]])
    print(header_str)
    print("-" * len(header_str))
    
    # Rows
    for i in range(len(TEST_SUITE)):
        test_name = TEST_SUITE[i]["name"]
        row_str = f"{test_name:<25} | "
        
        scores = []
        for scenario in SCENARIOS:
            # Find the result for this test in this scenario
            res = next(r for r in all_results[scenario['label']] if r["test_name"] == test_name)
            scores.append(f"{res['score']:>9.0f}%")
            
        row_str += " | ".join(scores)
        print(row_str)
        
    print("=" * 80)
    
    # Save
    out_file = OUTPUT_DIR / f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    with open(out_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"Detailed results saved to {out_file}")

if __name__ == '__main__':
    main()