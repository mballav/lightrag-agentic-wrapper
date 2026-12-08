# Evaluation report

Recorded 2026-12-08 13:58:51 UTC.

Dataset: musique
Questions evaluated: 100
Questions with an error: 0
Repeats: 2
Question runs: 200

## Aggregated

Pooled across every repeat.

### Answer quality

| | Comprehensiveness | Diversity | Empowerment | Overall |
| --- | --- | --- | --- | --- |
| **Overall (200)** |  |  |  |  |
| agentic | 96.0% | 96.5% | 91.0% | 92.0% |
| native | 1.0% | 1.5% | 1.5% | 1.5% |
| tie | 3.0% | 2.0% | 7.5% | 6.5% |
| **2hop (100)** |  |  |  |  |
| agentic | 98.0% | 98.0% | 96.0% | 95.0% |
| native | 1.0% | 1.0% | 2.0% | 1.0% |
| tie | 1.0% | 1.0% | 2.0% | 4.0% |
| **3hop1 (38)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 92.1% | 97.4% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 0.0% | 0.0% | 7.9% | 2.6% |
| **3hop2 (16)** |  |  |  |  |
| agentic | 93.8% | 93.8% | 81.2% | 93.8% |
| native | 0.0% | 6.2% | 0.0% | 0.0% |
| tie | 6.2% | 0.0% | 18.8% | 6.2% |
| **4hop1 (30)** |  |  |  |  |
| agentic | 96.7% | 100.0% | 86.7% | 86.7% |
| native | 0.0% | 0.0% | 3.3% | 3.3% |
| tie | 3.3% | 0.0% | 10.0% | 10.0% |
| **4hop2 (4)** |  |  |  |  |
| agentic | 50.0% | 50.0% | 50.0% | 50.0% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 50.0% | 50.0% | 50.0% | 50.0% |
| **4hop3 (12)** |  |  |  |  |
| agentic | 83.3% | 83.3% | 83.3% | 75.0% |
| native | 8.3% | 8.3% | 0.0% | 8.3% |
| tie | 8.3% | 8.3% | 16.7% | 16.7% |

### Retrieval

Native supporting-passage hit rate: 99.0%
Agentic supporting-passage hit rate: 100.0%

### Latency (seconds)

- Native: average 3.965, P50 3.872, P95 9.194
- Agentic: average 23.242, P50 20.784, P95 47.749

### Tokens and estimated cost

- Native: calls 200, input tokens 1356374, output tokens 47236, total tokens 1403610, estimated total 0.159255, estimated per question 0.000796, actual 0.191534
- Agentic: calls 1530, input tokens 20982307, output tokens 265446, total tokens 21247753, estimated total 9.542737, estimated per question 0.047714, actual 2.978171
- Judge: calls 400, input tokens 290706, output tokens 131611, total tokens 422317, estimated total 0.094876, estimated per question 0.000474, actual 0.095152

## Average

Mean of each figure across repeats.

### Answer quality

| | Comprehensiveness | Diversity | Empowerment | Overall |
| --- | --- | --- | --- | --- |
| **Overall (100)** |  |  |  |  |
| agentic | 96.0% | 96.5% | 91.0% | 92.0% |
| native | 1.0% | 1.5% | 1.5% | 1.5% |
| tie | 3.0% | 2.0% | 7.5% | 6.5% |
| **2hop (50)** |  |  |  |  |
| agentic | 98.0% | 98.0% | 96.0% | 95.0% |
| native | 1.0% | 1.0% | 2.0% | 1.0% |
| tie | 1.0% | 1.0% | 2.0% | 4.0% |
| **3hop1 (19)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 92.1% | 97.4% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 0.0% | 0.0% | 7.9% | 2.6% |
| **3hop2 (8)** |  |  |  |  |
| agentic | 93.8% | 93.8% | 81.2% | 93.8% |
| native | 0.0% | 6.2% | 0.0% | 0.0% |
| tie | 6.2% | 0.0% | 18.8% | 6.2% |
| **4hop1 (15)** |  |  |  |  |
| agentic | 96.7% | 100.0% | 86.7% | 86.7% |
| native | 0.0% | 0.0% | 3.3% | 3.3% |
| tie | 3.3% | 0.0% | 10.0% | 10.0% |
| **4hop2 (2)** |  |  |  |  |
| agentic | 50.0% | 50.0% | 50.0% | 50.0% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 50.0% | 50.0% | 50.0% | 50.0% |
| **4hop3 (6)** |  |  |  |  |
| agentic | 83.3% | 83.3% | 83.3% | 75.0% |
| native | 8.3% | 8.3% | 0.0% | 8.3% |
| tie | 8.3% | 8.3% | 16.7% | 16.7% |

### Retrieval

Native supporting-passage hit rate: 99.0%
Agentic supporting-passage hit rate: 100.0%

### Latency (seconds)

- Native: average 3.965, P50 3.552, P95 5.928
- Agentic: average 23.242, P50 20.439, P95 42.520

### Tokens and estimated cost

- Native: calls 100.000, input tokens 678187.000, output tokens 23618.000, total tokens 701805.000, estimated total 0.159255, estimated per question 0.001593, actual 0.191534
- Agentic: calls 765.000, input tokens 10491153.500, output tokens 132723.000, total tokens 10623876.500, estimated total 4.771368, estimated per question 0.047714, actual 1.489085
- Judge: calls 200.000, input tokens 145353.000, output tokens 65805.500, total tokens 211158.500, estimated total 0.047438, estimated per question 0.000474, actual 0.047576

Estimated cost uses the configured price map. Actual cost is present only when the provider returned one.

## Examples

### Agentic win

- 2hop__104095_40501: How many refugees emigrated to the country that Clara Peeters is a citizen of?
- 2hop__131061_54221: How early can you buy alcohol in the state encompassing Tracy-Causer Block?

### Native win

- 2hop__304852_758385: What administrative territorial entity contains the place where KPRM is licensed to broadcast to?
- 4hop1__836115_49925_13759_736921: Where is the district that the person who wanted to reform and address Vincentas Sladkevičius' religion preached a sermon on Marian devotion before his death located?

### Poor answers

None in this run.

