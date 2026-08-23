# Cyberbullying Detection: Zero-Shot LLM Labeling Experiments

![Methodology](Methodology.png)

This repository contains the complete experimental scripts, benchmark data, and results generated for the manuscript on applying Zero-Shot Large Language Models (LLMs) to Cyberbullying Detection.

## Directory Structure

*   `scripts/`: Contains the core Python scripts used to run the experiments, organized chronologically:
    *   `step01_manual_labeling.py`: Initial clustering and labeling setup.
    *   `step02_streaming_simulation.py` & `step03_streaming_simulation_genai.py`: Simulates data streaming and dynamic clustering.
    *   `step04_consensus_labeling.py`: Experiments on consensus labeling mechanisms.
    *   `step05_error_rate_analysis.py`: Error rate analysis on initial clusters.
    *   `step06_cross_language_generalizability.py`: Cross-language generalizability tests.
    *   `step07_multi_llm_comparison.py`: Multi-LLM performance evaluation.
    *   `step08_prompt_sensitivity.py`: Prompt sensitivity analysis.
    *   `step09_kmeans_vs_dbscan.py`: Algorithmic comparison between K-Means and DBSCAN.
    *   `step10_som_evaluation.py`: Evaluates Self-Organizing Map (SOM) clustering algorithm.
    *   `step11_tfidf_sensitivity.py`: Analyzes the sensitivity of TF-IDF preprocessing on clustering metrics.
    *   `step12_computational_benchmark.py`: Benchmarks the computational scalability of the pipeline across different batch sizes.
    *   `step13_benchmark_plots.py`: Generates stacked bar charts for the benchmarking results.
    *   `utils_generate_wordclouds.py`: Utility script for generating wordcloud visualizations.
*   `results/`: Contains the output data (CSVs) and generated plots (PNGs) addressing reviewer comments and final evaluations.
*   `data/`: Contains the processed datasets used for the experiments.

## Dependencies

To run these scripts, you will need the following Python libraries:
*   `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `minisom`, `ollama`
