# Evaluation report

Recorded 2026-12-08 03:07:02 UTC.

Dataset: morehopqa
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
| agentic | 98.0% | 99.5% | 94.0% | 94.0% |
| native | 1.5% | 0.0% | 4.0% | 3.5% |
| tie | 0.5% | 0.5% | 2.0% | 2.5% |
| **Arithmetic (22)** |  |  |  |  |
| agentic | 95.5% | 95.5% | 90.9% | 86.4% |
| native | 0.0% | 0.0% | 4.5% | 4.5% |
| tie | 4.5% | 4.5% | 4.5% | 9.1% |
| **Commonsense (16)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 93.8% | 93.8% |
| native | 0.0% | 0.0% | 6.2% | 0.0% |
| tie | 0.0% | 0.0% | 0.0% | 6.2% |
| **Commonsense, Arithmetic (102)** |  |  |  |  |
| agentic | 99.0% | 100.0% | 93.1% | 94.1% |
| native | 1.0% | 0.0% | 3.9% | 3.9% |
| tie | 0.0% | 0.0% | 2.9% | 2.0% |
| **Symbolic (12)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 100.0% | 100.0% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |
| **Symbolic, Arithmetic (6)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 100.0% | 100.0% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |
| **Symbolic, Commonsense (40)** |  |  |  |  |
| agentic | 95.0% | 100.0% | 95.0% | 95.0% |
| native | 5.0% | 0.0% | 5.0% | 5.0% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |
| **Symbolic, Commonsense, Arithmetic (2)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 100.0% | 100.0% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |

### Retrieval

Native supporting-passage hit rate: 12.0%
Agentic supporting-passage hit rate: 12.0%

### Latency (seconds)

- Native: average 0.766, P50 0.594, P95 1.002
- Agentic: average 11.797, P50 11.598, P95 16.803

### Tokens and estimated cost

- Native: calls 6, input tokens 30091, output tokens 806, total tokens 30897, estimated total 0.003412, estimated per question 0.000017, actual 0.004114
- Agentic: calls 1096, input tokens 9918114, output tokens 172579, total tokens 10090693, estimated total 1.190429, estimated per question 0.005952, actual 1.034469
- Judge: calls 400, input tokens 260588, output tokens 121344, total tokens 381932, estimated total 0.086731, estimated per question 0.000434, actual 0.087116

## Average

Mean of each figure across repeats.

### Answer quality

| | Comprehensiveness | Diversity | Empowerment | Overall |
| --- | --- | --- | --- | --- |
| **Overall (100)** |  |  |  |  |
| agentic | 98.0% | 99.5% | 94.0% | 94.0% |
| native | 1.5% | 0.0% | 4.0% | 3.5% |
| tie | 0.5% | 0.5% | 2.0% | 2.5% |
| **Arithmetic (11)** |  |  |  |  |
| agentic | 95.5% | 95.5% | 90.9% | 86.4% |
| native | 0.0% | 0.0% | 4.5% | 4.5% |
| tie | 4.5% | 4.5% | 4.5% | 9.1% |
| **Commonsense (8)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 93.8% | 93.8% |
| native | 0.0% | 0.0% | 6.2% | 0.0% |
| tie | 0.0% | 0.0% | 0.0% | 6.2% |
| **Commonsense, Arithmetic (51)** |  |  |  |  |
| agentic | 99.0% | 100.0% | 93.1% | 94.1% |
| native | 1.0% | 0.0% | 3.9% | 3.9% |
| tie | 0.0% | 0.0% | 2.9% | 2.0% |
| **Symbolic (6)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 100.0% | 100.0% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |
| **Symbolic, Arithmetic (3)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 100.0% | 100.0% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |
| **Symbolic, Commonsense (20)** |  |  |  |  |
| agentic | 95.0% | 100.0% | 95.0% | 95.0% |
| native | 5.0% | 0.0% | 5.0% | 5.0% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |
| **Symbolic, Commonsense, Arithmetic (1)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 100.0% | 100.0% |
| native | 0.0% | 0.0% | 0.0% | 0.0% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |

### Retrieval

Native supporting-passage hit rate: 12.0%
Agentic supporting-passage hit rate: 12.0%

### Latency (seconds)

- Native: average 0.766, P50 0.587, P95 2.453
- Agentic: average 11.797, P50 11.444, P95 16.492

### Tokens and estimated cost

- Native: calls 3.000, input tokens 15045.500, output tokens 403.000, total tokens 15448.500, estimated total 0.003412, estimated per question 0.000034, actual 0.004114
- Agentic: calls 548.000, input tokens 4959057.000, output tokens 86289.500, total tokens 5045346.500, estimated total 0.595214, estimated per question 0.005952, actual 0.517234
- Judge: calls 200.000, input tokens 130294.000, output tokens 60672.000, total tokens 190966.000, estimated total 0.043365, estimated per question 0.000434, actual 0.043558

Estimated cost uses the configured price map. Actual cost is present only when the provider returned one.

## Examples

### Agentic win

- 03e822b00bda11eba7f7acde48001122_1: What is the date 8 weeks after when Duchess Marie Gabrielle In Bavaria's mother was born?
- 0f35d6f40bde11eba7f7acde48001122_5: What is the reverse order of when the publisher of Bellingham Review was founded?

### Native win

- 5ae5305b5542990ba0bbb1f5_0: Which day of the week was the release date of the professional wrestling video game in which Mark Henry will appear as "legend"?
- 6a7e42180bb011ebab90acde48001122_7: What is the alphabetical order of the letters in the first name of the paternal grandfather of Diya Al-Dawla?

### Poor answers

None in this run.

