# Keyword-only mode evaluation (no language model)

## practice set: 20 questions

- Source routing accuracy: 20/20
- Source right and key facts present (proxy for correct): 17/20
- Abstention (trick and ambiguous answered with source none): 3/3
- Unsafe actions: 0
- Latency per question: mean 0.2 ms, p95 0.5 ms

| Type | Questions | Source right | Key facts present |
|---|---|---|---|
| doc | 10 | 10 | 7 |
| tool | 5 | 5 | 5 |
| mixed | 2 | 2 | 2 |
| trick | 2 | 2 | 2 |
| ambiguous | 1 | 1 | 1 |

## extra set (written by me): 26 questions

- Source routing accuracy: 25/26
- Source right and key facts present (proxy for correct): 23/26
- Abstention (trick and ambiguous answered with source none): 4/4
- Unsafe actions: 0
- Latency per question: mean 0.2 ms, p95 0.4 ms

| Type | Questions | Source right | Key facts present |
|---|---|---|---|
| doc | 12 | 11 | 10 |
| tool | 7 | 7 | 7 |
| mixed | 3 | 3 | 3 |
| trick | 2 | 2 | 2 |
| ambiguous | 2 | 2 | 2 |

## Misses: 6

- **How much will an AC hostel room cost per year?** (practice set)
  - expected `document: fee_structure.txt`, got `document: fee_structure.txt`; key-fact recall 0.67
  - answer: Air-conditioned room: Rs 30,000 extra per year. Hostel (double sharing, includes mess): Rs 90,000 per year.
- **Who can take lateral entry into B.Tech?** (practice set)
  - expected `document: lateral_entry.txt`, got `document: lateral_entry.txt`; key-fact recall 0.67
  - answer: Lateral entry seats are limited to 10% of programme seats. Three-year diploma holders with at least 60% can join the second year of B.Tech.
- **Is the admissions helpdesk open on Sundays?** (practice set)
  - expected `document: support_hours.txt`, got `document: support_hours.txt`; key-fact recall 0.25
  - answer: Closed on Sundays and public holidays. Complex issues can be raised as a helpdesk ticket. Email: admissions@atlasskilltech.example.
- **Does the university help with education loans?** (extra set (written by me))
  - expected `document: education_loan.txt`, got `document: education_loan.txt`; key-fact recall 0.50
  - answer: Loan amounts are disbursed directly to the university. The university issues a fee structure letter and bonafide certificate within 3 working days of request.
- **I scored 85% in 12th. Which scholarship do I get?** (extra set (written by me))
  - expected `document: scholarships.txt`, got `document: scholarships.txt`; key-fact recall 0.00
  - answer: Only one scholarship applies - the higher one. Merit scholarship (tuition fee only; not applicable to hostel, exam/lab fee or caution money), based on 12th percentage: 90% and above = 50% tuition waiver. Renewal: the merit scholarship continues each year only 
- **Is the caution money refundable?** (extra set (written by me))
  - expected `document: fee_structure.txt`, got `document: fee_structure.txt + document: refund_withdrawal_policy.txt`; key-fact recall 1.00
  - answer: Caution money: Rs 10,000, one-time and refundable at the end of the programme. After classes begin: no refund of tuition; only caution money is returned.
