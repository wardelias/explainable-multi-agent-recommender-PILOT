# MovieLens 1M · Content and ALS candidates

ALS trained on 575,281 distinct user–movie pairs with at least 4 stars. The model learned factors for 6,038 users and 3,533 films.

Both methods use the same seed users, five-film prompt histories, popularity pools and sampling rule. The content score uses the five films. ALS uses all positive ratings, including those outside the prompt history.

| User | Shared films out of 20 | Shared films in top 10 | Mean distance, content | Mean distance, ALS |
| --- | ---: | ---: | ---: | ---: |
| 336 | 2 | 0 | 0.490 | 0.570 |
| 2140 | 0 | 0 | 0.501 | 0.591 |

Distance is one minus mean MiniLM cosine similarity to the history centroid across all 20 candidates. Higher means less similar. This measures how the available choices changed. It cannot establish what the agents prefer or which list a user would like more.

Each column ranks its own 20 sampled films before the agents see a shuffled list. The first ten rows give the two recommender baselines. Bold ALS titles also appeared anywhere in the original 20. ALS scores are relative ranking values.

## User 336

The common history includes Puppet Master (1989), Hellraiser: Bloodline (1996), Howard the Duck (1986), Puppet Master III: Toulon's Revenge (1991), Twelve Monkeys (1995).

| Rank | Original content ranking | ALS ranking | ALS pool | ALS score |
| ---: | --- | --- | --- | ---: |
| 1 | Creepshow 2 (1987) | **U-571 (2000)** | Popular | 0.69902 |
| 2 | Phantoms (1998) | The Patriot (2000) | Popular | 0.54544 |
| 3 | King Kong Lives (1986) | Communion (1989) | Long tail | 0.32719 |
| 4 | Extreme Measures (1996) | Mary Poppins (1964) | Popular | 0.28177 |
| 5 | Outbreak (1995) | Rain Man (1988) | Popular | 0.23253 |
| 6 | Lethal Weapon 3 (1992) | **Dead Poets Society (1989)** | Popular | 0.18773 |
| 7 | Class of Nuke 'Em High (1986) | Tetsuo II: Body Hammer (1992) | Long tail | 0.16945 |
| 8 | Wild America (1997) | Crooklyn (1994) | Long tail | 0.13658 |
| 9 | Death Wish II (1982) | The Raven (1963) | Long tail | 0.13555 |
| 10 | Sleepy Hollow (1999) | Good Will Hunting (1997) | Popular | 0.13249 |
| 11 | Children of the Corn III (1994) | The Dark Half (1993) | Long tail | 0.11826 |
| 12 | The Quest (1996) | Phantasm IV: Oblivion (1998) | Long tail | 0.10613 |
| 13 | U-571 (2000) | Earthquake (1974) | Long tail | 0.10418 |
| 14 | Nightwatch (1997) | The Godfather (1972) | Popular | 0.10262 |
| 15 | The Lost World: Jurassic Park (1997) | The Rock (1996) | Popular | 0.09497 |
| 16 | Entrapment (1999) | Star Kid (1997) | Long tail | 0.09114 |
| 17 | Unforgiven (1992) | Balto (1995) | Long tail | 0.08857 |
| 18 | Dead Poets Society (1989) | Tales of Terror (1962) | Long tail | 0.07768 |
| 19 | The Little Mermaid (1989) | Moonstruck (1987) | Popular | 0.07652 |
| 20 | The Killing Fields (1984) | Ferris Bueller's Day Off (1986) | Popular | 0.05126 |

## User 2140

The common history includes The Unbearable Lightness of Being (1988), Gandhi (1982), When Harry Met Sally... (1989), The Naked Gun: From the Files of Police Squad! (1988), The Taking of Pelham One Two Three (1974).

| Rank | Original content ranking | ALS ranking | ALS pool | ALS score |
| ---: | --- | --- | --- | ---: |
| 1 | Light of Day (1987) | Monty Python's Life of Brian (1979) | Popular | 0.78854 |
| 2 | And the Ship Sails On (E la nave va) (1984) | Full Metal Jacket (1987) | Popular | 0.74537 |
| 3 | Back to the Future Part II (1989) | Parenthood (1989) | Popular | 0.67336 |
| 4 | Fatal Attraction (1987) | Snow White and the Seven Dwarfs (1937) | Popular | 0.50869 |
| 5 | Plenty (1985) | Planet of the Apes (1968) | Popular | 0.49555 |
| 6 | Assassination (1987) | Four Weddings and a Funeral (1994) | Popular | 0.40527 |
| 7 | Gremlins (1984) | The Women (1939) | Long tail | 0.39645 |
| 8 | Paris, Texas (1984) | Good Will Hunting (1997) | Popular | 0.34360 |
| 9 | Young Doctors in Love (1982) | Magnolia (1999) | Popular | 0.26489 |
| 10 | Tex (1982) | The Kid (1921) | Long tail | 0.25765 |
| 11 | Class of Nuke 'Em High (1986) | JFK (1991) | Popular | 0.21647 |
| 12 | Mediterraneo (1991) | The Pope of Greenwich Village (1984) | Long tail | 0.20580 |
| 13 | A Dog's Life (1920) | Niagara (1953) | Long tail | 0.18499 |
| 14 | Rushmore (1998) | Suddenly, Last Summer (1959) | Long tail | 0.16579 |
| 15 | Batman Forever (1995) | GoldenEye (1995) | Popular | 0.14944 |
| 16 | Schindler's List (1993) | Crimes of the Heart (1986) | Long tail | 0.14676 |
| 17 | Trainspotting (1996) | Safe (1995) | Long tail | 0.13285 |
| 18 | Dark City (1998) | Monsieur Verdoux (1947) | Long tail | 0.12330 |
| 19 | Frequency (2000) | Wide Awake (1998) | Long tail | 0.10827 |
| 20 | Notting Hill (1999) | Candleshoe (1977) | Long tail | 0.10111 |
