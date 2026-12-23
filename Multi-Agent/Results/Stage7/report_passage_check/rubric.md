# Rubric for the source support of cited report passages

Each cited passage of a strategic report is compared with the full text of the evidence records that it cites. The question is only whether these records support the passage as written. The verdict scale is that of the Stage 7 semantic audit (`Stage7/prompts.py`).

1. Use only the records cited in the passage, and no other source or background knowledge.
2. Preserve the scope, polarity, modality, time period, population and causal strength of the source. A record on the same topic is not direct support.
3. A citation or a cautious tone does not count as support in itself.

| Verdict | Meaning |
|---|---|
| `DIRECT_SUPPORT` | The records directly support the material proposition as written, including its qualifiers. |
| `PARTIAL_SUPPORT` | The records support a narrower proposition; the passage goes beyond them in scope, strength, time, population, causality or detail. |
| `TOPICAL_ONLY` | The records concern the topic but do not support the proposition. |
| `INSUFFICIENT_EVIDENCE` | The records do not allow a decision. |
| `CONTRADICTS` | The records conflict with the proposition. |

A passage may combine a fact from a source with an inference of the assessment or a remark on missing evidence. If the passage marks this part as the assessment's own and the rest is directly supported, the combination does not lower the verdict. If the passage presents the inference as a statement of the source, it does.

Every passage that is not directly supported, and every passage that the earlier semantic audit had flagged, is corrected: the corrected wording states what the source says, keeps its qualifiers and marks any remaining judgment as that of the assessment. All original citations are kept.
