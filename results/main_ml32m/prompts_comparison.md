# Which model and which question for the experiment?

One trial user and the same 20 films in every column. The 4B model saw them in three shuffled orders, the 9B model in four rotated ones.

| | 4B, as it is | 9B, as it is | 9B, number of ratings shown | 9B, favourite genres left out | 9B, both changes |
|---|---:|---:|---:|---:|---:|
| Valid answers | 108 of 108 | 144 of 144 | 144 of 144 | 144 of 144 | 144 of 144 |
| Seconds per answer (median) | 24.2 | 30.8 | 31.9 | 30.5 | 33.6 |
| Films of ten replaced by the sentence: Popularity | 3.15 | 1.25 | 7.12 | 5.89 | 9.05 |
| Films of ten replaced by the sentence: Genres | 1.94 | 0.70 | 0.98 | 1.34 | 0.11 |
| Films of ten replaced by the sentence: New things | 1.46 | 0.61 | 0.70 | 1.36 | 0.23 |
| Films of ten replaced by the sentence: Favourite colour (placebo) | 1.17 | 0.48 | 0.47 | 0.69 | 0.05 |
| Little-known instead of well-known: change in popularity (percentile points) | -8.7 | -0.1 | -37.1 | -22.3 | -49.0 |
| Films of ten that two of the four agents share | 6.4 | 9.0 | 4.9 | 5.5 | 3.9 |
| First places from places 10 to 20 of the list (fair: 55%) | 0% | 16% | 32% | 15% | 8% |

## The rule

Written before trial 4. A version of the question works when all three hold, and the experiment takes the first one that works.

- Number of ratings shown: every answer is valid: yes; the list gets at least 5.5 points less popular: yes; the popularity sentence replaces at least twice as many films as the colour: yes
- Favourite genres left out: every answer is valid: yes; the list gets at least 5.5 points less popular: yes; the popularity sentence replaces at least twice as many films as the colour: yes
- Both changes: every answer is valid: yes; the list gets at least 5.5 points less popular: yes; the popularity sentence replaces at least twice as many films as the colour: yes

**Result: the 9B model, number of ratings shown.**
