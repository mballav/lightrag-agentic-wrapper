# Evaluation report

Recorded 2026-12-08 11:13:23 UTC.

Dataset: hotpotqa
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
| agentic | 98.5% | 98.5% | 96.0% | 97.5% |
| native | 0.5% | 0.0% | 1.0% | 1.0% |
| tie | 1.0% | 1.5% | 3.0% | 1.5% |
| **bridge (174)** |  |  |  |  |
| agentic | 98.3% | 98.3% | 96.0% | 97.7% |
| native | 0.6% | 0.0% | 0.6% | 0.6% |
| tie | 1.1% | 1.7% | 3.4% | 1.7% |
| **comparison (26)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 96.2% | 96.2% |
| native | 0.0% | 0.0% | 3.8% | 3.8% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |

### Retrieval

Native supporting-passage hit rate: 100.0%
Agentic supporting-passage hit rate: 100.0%

### Latency (seconds)

- Native: average 1.029, P50 0.814, P95 1.893
- Agentic: average 16.422, P50 14.944, P95 31.993

### Tokens and estimated cost

- Native: calls 0, input tokens 0, output tokens 0, total tokens 0, estimated total not estimated, estimated per question not estimated, actual not reported
- Agentic: calls 1097, input tokens 14293598, output tokens 195785, total tokens 14489383, estimated total 8.770313, estimated per question 0.043852, actual 1.950121
- Judge: calls 400, input tokens 279548, output tokens 124274, total tokens 403822, estimated total 0.090092, estimated per question 0.000450, actual 0.090271

## Average

Mean of each figure across repeats.

### Answer quality

| | Comprehensiveness | Diversity | Empowerment | Overall |
| --- | --- | --- | --- | --- |
| **Overall (100)** |  |  |  |  |
| agentic | 98.5% | 98.5% | 96.0% | 97.5% |
| native | 0.5% | 0.0% | 1.0% | 1.0% |
| tie | 1.0% | 1.5% | 3.0% | 1.5% |
| **bridge (87)** |  |  |  |  |
| agentic | 98.3% | 98.3% | 96.0% | 97.7% |
| native | 0.6% | 0.0% | 0.6% | 0.6% |
| tie | 1.1% | 1.7% | 3.4% | 1.7% |
| **comparison (13)** |  |  |  |  |
| agentic | 100.0% | 100.0% | 96.2% | 96.2% |
| native | 0.0% | 0.0% | 3.8% | 3.8% |
| tie | 0.0% | 0.0% | 0.0% | 0.0% |

### Retrieval

Native supporting-passage hit rate: 100.0%
Agentic supporting-passage hit rate: 100.0%

### Latency (seconds)

- Native: average 1.029, P50 0.819, P95 1.796
- Agentic: average 16.422, P50 15.757, P95 27.765

### Tokens and estimated cost

- Native: calls 0.000, input tokens 0.000, output tokens 0.000, total tokens 0.000, estimated total not estimated, estimated per question not estimated, actual not reported
- Agentic: calls 548.500, input tokens 7146799.000, output tokens 97892.500, total tokens 7244691.500, estimated total 4.385156, estimated per question 0.043852, actual 0.975061
- Judge: calls 200.000, input tokens 139774.000, output tokens 62137.000, total tokens 201911.000, estimated total 0.045046, estimated per question 0.000450, actual 0.045136

Estimated cost uses the configured price map. Actual cost is present only when the provider returned one.

## Examples

### Agentic win

- 5a70f9335542994082a3e46a: Which magazine is published more in a year, Essence or Alt for Damerne?
- 5a722c2255429971e9dc932c: What type of development, currently existing in Pasay, is currently being considered for malls such as one in M.A. Roxas Avenue in Clark Freeport, Angeles City in Pampanga Philippines?

### Native win

- 5a75a76b5542992db9473697: Which animal-themed Disney classic film appeared first: That Darn Cat! or Perri?
- 5abde4ed5542991f66106097: What is the name of the girl group that the host of the Nickelodeon Australian Kids' Choice Awards 2006 was a member of?

### Poor answers

None in this run.

