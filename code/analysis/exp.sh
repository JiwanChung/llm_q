python run.py --gen_model microsoft/Phi-4-mini-reasoning --score_model microsoft/Phi-4-mini-reasoning
python run.py --gen_model microsoft/Phi-4-mini-reasoning --score_model microsoft/Phi-4-mini-instruct

python run.py --gen_model agentica-org/DeepScaleR-1.5B-Preview --score_model agentica-org/DeepScaleR-1.5B-Preview
python run.py --gen_model agentica-org/DeepScaleR-1.5B-Preview --score_model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
python run.py --gen_model agentica-org/DeepScaleR-1.5B-Preview --score_model Qwen/Qwen2.5-1.5B-Instruct

python run.py --gen_model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --score_model agentica-org/DeepScaleR-1.5B-Preview
python run.py --gen_model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --score_model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
python run.py --gen_model agentica-org/DeepScaleR-1.5B-Preview --score_model Qwen/Qwen2.5-1.5B-Instruct
