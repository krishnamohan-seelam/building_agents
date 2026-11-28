# Evaluation question set (draft, awaiting the author's review)

Purpose: compare chunk sizes and `top_k` on more than the four S8 questions.

## How the expected answers were checked

Each page was found with a local keyword search of the PDF's cleaned text, and the matching excerpt was read.
No OpenAI calls were made, and the app's own search was not used, so it did not influence the choice of questions.
Pages are **PDF page numbers**, as shown in citations. Other pages may also support an answer.

## Scoring

- **Search:** a hit means at least one expected page is among the retrieved chunks. Record the best rank.
  A hit on the page does not prove that the retrieved chunk holds the answer, so check the answer too.
- **Answer:** correct when it contains the expected answer and adds no wrong claim.
- **Citation:** every cited label exactly matches a retrieved one, and at least one supports the answer.
- **Unanswerable:** correct when the app says it doesn't know and cites nothing.

If review or a test run shows that another page also answers a question, add it here before comparing settings.

## A. New answerable questions (25)

Type: **fact** is a single detail; **explain** needs a reason, method or definition.

| ID | Book | Type | Question | Expected answer | Pages |
| --- | --- | --- | --- | --- | --- |
| Q01 | 1 | fact | Who owns the only Sorcerer's Stone known to exist? | Nicolas Flamel | 198 |
| Q02 | 1 | fact | What is Harry's wand made of? | Holly and phoenix feather | 82 |
| Q03 | 1 | explain | What does the Mirror of Erised show a person? | The deepest desire of their heart | 192 |
| Q04 | 1 | explain | How can someone get past Fluffy? | Play music so that it falls asleep | 237 |
| Q05 | 2 | explain | How did Dobby become free? | His master threw a sock, which Dobby caught | 562, 563 |
| Q06 | 2 | explain | How did the monster from the Chamber move around the castle unseen? | Through the pipes (plumbing) | 523, 524 |
| Q07 | 2 | explain | What do the letters of Tom Marvolo Riddle's name spell when rearranged? | "I am Lord Voldemort" | 542 |
| Q08 | 3 | fact | Who was Ron's pet rat really? | Peter Pettigrew | 881 |
| Q09 | 3 | fact | Who gave Harry the Marauder's Map? | Fred and George Weasley | 732 |
| Q10 | 3 | fact | Which of the Marauder's Map makers was Professor Lupin? | Moony | 864 |
| Q11 | 3 | explain | How did Hermione manage to attend all her lessons? | With a Time-Turner from Professor McGonagall | 906 |
| Q12 | 4 | fact | Which dragon did Harry face in the first task? | The Hungarian Horntail | 1241 |
| Q13 | 4 | explain | How was Harry able to breathe underwater in the second task? | Gillyweed gave him gills | 1360 |
| Q14 | 4 | fact | What does S.P.E.W. stand for? | Society for the Promotion of Elfish Welfare | 1134 |
| Q15 | 4 | explain | Who was posing as Mad-Eye Moody, and how? | Barty Crouch's son, using Polyjuice Potion | 1516, 1517, 1518 |
| Q16 | 5 | explain | What do the initials D.A. stand for, and why was that name chosen? | Dumbledore's Army (also "Defense Association"), because it is the Ministry's worst fear | 1946 |
| Q17 | 5 | fact | What is the address of the Order of the Phoenix's headquarters? | Number twelve, Grimmauld Place, London | 1625 |
| Q18 | 5 | explain | Why can only some people see thestrals? | Only people who have seen death can see them | 1999 |
| Q19 | 6 | fact | Who is the Half-Blood Prince? | Snape | 2926 |
| Q20 | 6 | explain | What does Felix Felicis do? | It makes the drinker lucky ("liquid luck") | 2572 |
| Q21 | 6 | explain | What is a Horcrux? | An object in which a person has hidden part of their soul | 2833 |
| Q22 | 7 | fact | What is the full name of the person with the initials R.A.B.? | Regulus Arcturus Black | 3131 |
| Q23 | 7 | fact | What are the three Deathly Hallows? | The Elder Wand, the Resurrection Stone and the Cloak of Invisibility | 3325 |
| Q24 | 7 | fact | Who killed Voldemort's great snake, and how? | Neville cut off its head with the silver blade he drew from the hat | 3601 |
| Q25 | 7 | fact | What did Harry carve on Dobby's gravestone? | "Here lies Dobby, a free elf" | 3386 |

## B. New unanswerable questions (2)

A search for "smartphone", "mobile phone", "internet" and "email" found no matching page.

| ID | Question | Expected |
| --- | --- | --- |
| U01 | What model of smartphone does Hermione use? | Doesn't know; no citation |
| U02 | What is Uncle Vernon's email address? | Doesn't know; no citation |

## C. Original S8 questions (4)

`top_k: 20` was chosen after looking at T2, so report these **separately** from sections A and B.

| ID | Question | Expected answer | Pages |
| --- | --- | --- | --- |
| T1 | Who introduced himself as Keeper of Keys and Grounds at Hogwarts? | Hagrid | 52 (book 1, ch. 4) |
| T2 | What is the name of the Weasleys' house? | The Burrow | 308 (book 2) |
| T3 | What does a Patronus protect against? | Dementors | 771 (book 3) |
| T4 | What is Harry's dentist's name? | Doesn't know; no citation | none |

T4 check: the four indexed pages that mention "dentist" (PDF pages 180, 475, 970 and 1287) were read as excerpts,
and none names a dentist of Harry's.

## Gaps in this draft

- Every answerable question can be answered from one to three neighbouring pages. There are none that combine
  distant scenes or several books, so this set does not test that.
- The "explain" questions are mostly short explanations. They may not show much benefit from larger chunks.
- Many questions use distinctive names, which may make search easier than vaguer, everyday wording would.
- The unanswerable questions about phones and email are easy to refuse. T4 is a harder test, because the books
  do mention dentists.
