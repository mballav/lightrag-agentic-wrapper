Set-Location $PSScriptRoot

$env:POSTGRES_HOST = "127.0.0.1"
$env:NEO4J_URI = "neo4j://127.0.0.1:7687"
$env:MILVUS_URI = "http://127.0.0.1:19530"
$env:LOG_LEVEL = "INFO"
$env:PYTHONUNBUFFERED = "1"

##################################################################
# FanOutQA
##################################################################

# .\.venv\Scripts\python.exe -u -m lightrag_wrapper.evaluation `
#     --dataset fanoutqa `
#     --data data/eval/datasets/fanoutqa_dev.json `
#     --limit 1 `
#     --seed 0 `
#     --repeat 1 `
#     --workspace fanoutqa `
#     --working-dir data/eval/fanoutqa/rag_storage `
#     --disable-rerank `
#     --ingest-only


##################################################################
# HotpotQA
##################################################################

# .venv\Scripts\python.exe -u -m lightrag_wrapper.evaluation `
#     --dataset hotpotqa `
#     --data data/eval/datasets/hotpot_dev_distractor_v1.json `
#     --limit 100 `
#     --seed 0 `
#     --repeat 2 `
#     --model-profile openai `
#     --workspace hotpotqa `
#     --working-dir data/eval/hotpotqa/rag_storage `
#     --disable-rerank
    # --disable-rerank `
    # --question-id cc2516f80bd911eba7f7acde48001122_8
    # --question-id cc2516f80bd911eba7f7acde48001122_8,5ae5305b5542990ba0bbb1f5_0,78c31f420bb011ebab90acde48001122_18
    # --ingest-only

##################################################################
# MoreHopQA
##################################################################

# .\.venv\Scripts\python.exe -u -m lightrag_wrapper.evaluation `
#     --dataset morehopqa `
#     --data data/eval/datasets/morehopqa_verified.json `
#     --limit 100 `
#     --seed 0 `
#     --repeat 2 `
#     --model-profile openai `
#     --workspace morehopqa `
#     --working-dir data/eval/morehopqa/rag_storage `
#     --disable-rerank
    # --disable-rerank `
    # --question-id cc2516f80bd911eba7f7acde48001122_8
    # --question-id cc2516f80bd911eba7f7acde48001122_8,5ae5305b5542990ba0bbb1f5_0,78c31f420bb011ebab90acde48001122_18
    # --ingest-only

##################################################################
# Musique
##################################################################
.\.venv\Scripts\python.exe -u -m lightrag_wrapper.evaluation `
    --dataset musique `
    --data data/eval/datasets/musique_ans_v1.0_dev.jsonl `
    --limit 100 `
    --seed 0 `
    --repeat 2 `
    --model-profile openai `
    --workspace musique `
    --working-dir data/eval/musique/rag_storage `
    --disable-rerank
    # --ingest-only
