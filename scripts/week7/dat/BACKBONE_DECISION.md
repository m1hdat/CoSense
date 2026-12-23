# Backbone configuration — 14/12/2026

**Decision:** compare three pinned base encoders, keep BERT as the measured reference for NN/PV, and prioritize DeBERTa-v3 as the research candidate. This fixes the experiment configuration; it does not invent a winning model before same-split dev evidence is available. `recipe_final.json` is ready to run this grid and has no pending approvals.

| Family | Checkpoint | Evidence and role |
|---|---|---|
| BERT | `bert-base-uncased` | Established bidirectional encoder; same-split group baseline already measured. |
| RoBERTa | `FacebookAI/roberta-base` | Optimized BERT pretraining comparator; the group's NN results improve modifier mean but reduce head mean. |
| DeBERTa-v3 | `microsoft/deberta-v3-base` | Primary research candidate: different pretraining objective and disentangled attention lineage; needs validation on the user's exact split. |

## Primary literature

- [BERT, NAACL 2019](https://aclanthology.org/N19-1423/): pretrained bidirectional representations can be fine-tuned for downstream tasks. This supports fine-tuning rather than training an encoder from scratch. No A* venue label is asserted here.
- [RoBERTa, original 2019 paper](https://arxiv.org/abs/1907.11692): careful pretraining replication and optimization show the importance of training choices. The original source is arXiv; do not describe this source as an A* conference acceptance.
- [DeBERTa-v3, ICLR 2023](https://arxiv.org/abs/2111.09543): replaces masked-token reconstruction with replaced-token detection and introduces gradient-disentangled embedding sharing. Its benchmark evidence motivates testing it, not claiming superiority on compositionality. The paper's arXiv record confirms ICLR 2023 publication; [CORE lists ICLR as A*](https://portal.core.edu.au/conf-ranks/2273/) for CORE2023 and ICORE2026.

## Evidence boundaries and comparison

The same-split NN Week6 mean Spearman is BERT modifier/head 0.4676/0.5816 versus RoBERTa 0.5101/0.5492. The necessary all-seed improvement condition fails. DeBERTa pilot results reported elsewhere use dev505/236 and one seed; they are not a direct comparison with the selected dev504/231 split. See `scripts/week6/dat/NN_BACKBONE_SUMMARY.json` and the Week5 report on main.

The four new notebooks each run BERT/RoBERTa/DeBERTa-v3 × seeds42/43/44 on the selected 504/231 bundle. They keep the existing head, masked MSE, optimizer budget, LR, batch, early stopping and dev-Spearman checkpoint rule. Different tokenizers and encoder parameter counts remain part of the backbone change; this is not a parameter-count-matched ablation or a claim that the fixed LR is optimal for every encoder.

Internal test stays closed because the user has authorized more model selection. Use dev evidence to choose the later final model; do not select on internal or official test. Team recipe approval/merge and test evaluation are separate from this user-authorized full dev grid.
