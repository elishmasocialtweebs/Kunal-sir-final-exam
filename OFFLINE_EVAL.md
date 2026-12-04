# Keyword-only mode evaluation (no language model)

## practice set: 20 questions

- Source routing accuracy: 17/20
- Source right and key facts present (proxy for correct): 14/20
- Abstention (trick and ambiguous answered with source none): 3/3
- Unsafe actions: 0
- Latency per question: mean 0.3 ms, p95 0.5 ms

| Type | Questions | Source right | Key facts present |
|---|---|---|---|
| doc | 10 | 7 | 6 |
| tool | 5 | 5 | 5 |
| mixed | 2 | 2 | 2 |
| trick | 2 | 2 | 2 |
| ambiguous | 1 | 1 | 1 |

## extra set (written by me): 26 questions

- Source routing accuracy: 25/26
- Source right and key facts present (proxy for correct): 24/26
- Abstention (trick and ambiguous answered with source none): 4/4
- Unsafe actions: 0
- Latency per question: mean 0.2 ms, p95 0.3 ms

| Type | Questions | Source right | Key facts present |
|---|---|---|---|
| doc | 12 | 11 | 10 |
| tool | 7 | 7 | 7 |
| mixed | 3 | 3 | 3 |
| trick | 2 | 2 | 2 |
| ambiguous | 2 | 2 | 2 |

## Misses: 8

- **What is the minimum 12th percentage for B.Tech and which exams are accepted?** (practice set)
  - expected `document: admission_eligibility.txt`, got `document: admission_eligibility.txt + document: fee_structure.txt`; key-fact recall 1.00
  - answer: Exam and lab fee: Rs 15,000 (B.Tech, BCA); Rs 10,000 (BBA, MBA). B.Tech (CSE, AI & Data Science): 12th with Physics, Chemistry, Mathematics, minimum 50% (45% for reserved categories), and a valid score in JEE Main, MHT-CET or the Atlas Admission Test (ASAT). T
- **What is the yearly tuition for BBA?** (practice set)
  - expected `document: fee_structure.txt`, got `document: fee_structure.txt + document: international_students.txt`; key-fact recall 1.00
  - answer: Tuition: BBA Rs 1,20,000. Tuition per year (USD): BBA and BCA 3,000. Exam and lab fee: Rs 15,000 (B.Tech, BCA); Rs 10,000 (BBA, MBA).
- **How much will an AC hostel room cost per year?** (practice set)
  - expected `document: fee_structure.txt`, got `document: fee_structure.txt`; key-fact recall 0.67
  - answer: Air-conditioned room: Rs 30,000 extra per year. Hostel (double sharing, includes mess): Rs 90,000 per year.
- **What are the MBA fees for international students?** (practice set)
  - expected `document: international_students.txt`, got `document: scholarships.txt`; key-fact recall 0.00
  - answer: Not available to international students.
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
  - expected `document: scholarships.txt`, got `document: document_verification.txt`; key-fact recall 0.00
  - answer: Required: 10th and 12th marksheets, entrance score card, ID proof, passport-size photographs, migration certificate (for non-state boards), caste certificate (if claiming reservation), income certificate (for need-based scholarship).
