# Full Precision versus Quantized

Created by [Wayne Workman](https://github.com/wayneworkman)

[![Blog](https://img.shields.io/badge/Blog-wayne.theworkmans.us-blue)](https://wayne.theworkmans.us/)
[![GitHub](https://img.shields.io/badge/GitHub-wayneworkman-181717?logo=github)](https://github.com/wayneworkman)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Wayne_Workman-0077B5?logo=linkedin)](https://www.linkedin.com/in/wayne-workman-a8b37b353/)
[![SpinnyLights](https://img.shields.io/badge/SpinnyLights-wayneworkman-764ba2)](https://spinnylights.com/wayneworkman)

## Introduction

This project aims to explore and highlight the performance differences between full precision (BF16) and quantized precision (8-bit) models. By benchmarking these models on a suite of coding challenges, we can better understand the trade-offs between precision and computational efficiency. I believe that understanding these differences can help researchers and practitioners make informed decisions about model selection and deployment.

## Project Overview

### Key Features

- **Benchmarking Models**: The script, `full_precision_versus_quantized.py`, runs a series of automated tests against both full precision (BF16) and quantized precision (8-bit) models of the Qwen 2.5 7B architecture.
- **Automated Test Suite**: The test suite includes a variety of coding challenges designed to test different aspects of the models' capabilities, such as:
  - **Time String Parser**: Convert time strings (e.g., "1d 2h 30m") into total seconds.
  - **Priority Processor**: Sort items based on priority while maintaining stability.
  - **Hex Color Averager**: Average hex color codes.
  - **Date Difference**: Calculate the difference between two dates without using a calendar library.
  - **JSON Path Finder**: Navigate through nested data structures.
  - **URL Query Parser**: Parse URL query strings.
  - **Inventory Ledger**: Track inventory transactions.
  - **Semantic Version Sort**: Sort version numbers semantically.
  - **Dependency Resolution**: Resolve task dependencies.
  - **Manual Subnet Calc**: Perform subnet calculations.
  - **Water Tank Sim**: Simulate a water tank with a leak and a pump.

  Note: These tests were included because there was a variance between the model performance. Questions where both models scored 100%, or where both models scored 0%, are excluded from the test suite.

### Benchmarking Process

- **consistent randomness**: Consistent initial randomness is used throughout the testing. Specifically, the script seeds the random number generator with a formula that ensures the same seed is used across iterations of the benchmark tests.
- **Model Loading**: The script dynamically loads the specified models with the appropriate precision settings.
- **Code Generation and Evaluation**: For each test, the script generates code based on the provided prompts and evaluates its correctness.
- **Results Collection**: Detailed results are collected and saved to a JSON file.

## Usage

To run the benchmark:
1. Ensure you have the required dependencies installed: `pip3 -r install requirements.txt`
2. Execute the script: `python3 full_precision_versus_quantized.py`

## Benchmark Results

The benchmark results are saved to a JSON file in the `OUTPUT_DIR` directory, which is set to the user's home directory by default. The results include scores for each test across the different model configurations.

## Results

These files are included from my largest run of this test suite:

- `benchmark_results_20260114_2052.json` - the scores of each model per test.
- `output.txt` - the stdout from the test run.


Using Qwen/Qwen-2.5-7b-instruct full-precision versus 8-bit precision, with 20 prompts per test per model, below are the success rates per test.

The results are interesting. Overall, full-precision outperforms half-precision by far. Curiously, half-precision outperformed for "Priority Processor" and "Manual Subnet Calc".

```
================================================================================
TEST NAME                 | 7B-BF16    | 7B-8bit   
---------------------------------------------------
Time String Parser        |       100% |        55%
Priority Processor        |        80% |       100%
Hex Color Averager        |        20% |         0%
Date Difference           |       100% |        35%
JSON Path Finder          |       100% |        30%
URL Query Parser          |       100% |        90%
Inventory Ledger          |       100% |        60%
Semantic Version Sort     |       100% |        35%
Dependency Resolution     |       100% |         0%
Manual Subnet Calc        |        65% |        85%
Water Tank Sim            |        85% |        35%
================================================================================
```

## Next Steps

Future improvements could include expanding the test suite, optimizing the model loading process, and enhancing the reporting mechanism.