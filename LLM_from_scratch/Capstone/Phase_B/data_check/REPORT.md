# TinyStories data-quality report

Stories scanned: 2,141,709 (4 train files + validation). Single process, 476s for the raw pass.
Counts are stories (a story is counted once per category). Percentages are of all stories.

Sampling: the raw pass checked every story exactly, except the slower regex checks (rows marked [est. x3 sample]), which ran on every 3rd story and are scaled x3. The after-cleaning pass (clean_story is slow) ran on every 4th story (row % 4 == 0) and every count is scaled x4 (x12 for the [est.] rows), so after-numbers are estimates (+/- a few %); duplicates are only counted on the raw pass.

## Category table

| category | before | % | after cleaning | % |
|---|---:|---:|---:|---:|
| space before newline | 754,666 | 35.237% | 0 | 0.000% |
| exact duplicate (2nd+ copy, train+val) | 327,071 | 15.271% | n/a (dedup helper removes them) | - |
| leftover 'a-euro' (U+00E2 U+20AC) | 130,796 | 6.107% | 0 | 0.000% |
| ftfy would change the text | 130,390 | 6.088% | 0 | 0.000% |
| mojibake (ftfy encode/decode fix) | 65,779 | 3.071% | 0 | 0.000% |
| 'The end' trailer line | 64,750 | 3.023% | 0 | 0.000% |
| TAG ONLY: dark-content keyword (death/gun/wine/...) [est. x3 sample] | 42,144 | 1.968% | 41,328 | 1.949% |
| cut off (no closing punctuation) | 24,345 | 1.137% | 0 | 0.000% |
| doubled word (the the) [est. x3 sample] | 22,005 | 1.027% | 21,552 | 1.016% |
| run of 2+ spaces [est. x3 sample] | 15,063 | 0.703% | 0 | 0.000% |
| doubled/odd punctuation (.. !". ,,) [est. x3 sample] | 14,706 | 0.687% | 48 | 0.002% |
| odd number of straight double quotes | 11,298 | 0.528% | 4,216 | 0.199% |
| validation story also in train | 6,601 | 0.308% | n/a (dedup helper removes them) | - |
| script-format lines (Mom: "...") | 4,009 | 0.187% | 4,336 | 0.204% |
| meta phrasing (The bad/good ending, payoff, foreshadow) [est. x3 sample] | 3,714 | 0.173% | 408 | 0.019% |
| missing space (Mommy,what / andMaria) [est. x3 sample] | 2,877 | 0.134% | 36 | 0.002% |
| 'As an AI' / refusal text [est. x3 sample] | 1,740 | 0.081% | 1,824 | 0.086% |
| meta lines (Words:, Summary:, Features:, ...) [est. x3 sample] | 1,524 | 0.071% | 0 | 0.000% |
| repeated sentence (>=3x, >=6 words) [est. x3 sample] | 1,395 | 0.065% | 1,152 | 0.054% |
| capitalised 'True' mid-sentence (name/adjective bug) [est. x3 sample] | 1,386 | 0.065% | 0 | 0.000% |
| 3+ newlines | 997 | 0.047% | 0 | 0.000% |
| stray U+00C2/U+00C3 (other mojibake) | 580 | 0.027% | 0 | 0.000% |
| very long (>800 words) | 465 | 0.022% | 0 | 0.000% |
| starts lowercase / odd start | 352 | 0.016% | 0 | 0.000% |
| several stories or numbering | 249 | 0.012% | 224 | 0.011% |
| very short (<20 words) | 244 | 0.011% | 0 | 0.000% |
| mostly non-English / non-Latin [est. x3 sample] | 207 | 0.010% | 0 | 0.000% |
| stray U+00C2 (nbsp mojibake) | 176 | 0.008% | 0 | 0.000% |
| unicode/invisible space | 93 | 0.004% | 4 | 0.000% |
| divider lines (---, ***, ###) | 40 | 0.002% | 0 | 0.000% |
| tab | 28 | 0.001% | 0 | 0.000% |
| html tag (<br> ...) | 13 | 0.001% | 0 | 0.000% |
| shouting caps (6+ all-caps words in a row) [est. x3 sample] | 9 | 0.000% | 12 | 0.001% |
| url or email [est. x3 sample] | 6 | 0.000% | 0 | 0.000% |
| html entity (&amp; &#39; ...) | 4 | 0.000% | 0 | 0.000% |

After-cleaning percentages are of the 2,120,836 kept stories (raw 2,141,709; dropped 20,873 = 0.975%).

Duplicates: 326,643 duplicated stories; most copies of one story: 230. Groups by number of copies: {'2': 326442, '3': 200, '230': 1}.

## Dropped by keep_story (in order of the rules)

| rule | stories | % of all |
|---|---:|---:|
| cut off | 13,444 | 0.628% |
| leaked meta text / numbering | 4,588 | 0.214% |
| 'True' used as a name | 1,484 | 0.069% |
| too long | 460 | 0.021% |
| bad start | 276 | 0.013% |
| too short | 272 | 0.013% |
| repeated-sentence loop | 264 | 0.012% |
| markup / url / divider | 80 | 0.004% |
| broken encoding left | 8 | 0.000% |
| glued words left | 4 | 0.000% |
| not English | 4 | 0.000% |

## ftfy fixes that fire (raw data; stories flagged by ftfy)

| fix | stories |
|---|---:|
| apply:uncurl_quotes | 118,737 |
| decode:utf-8 | 65,779 |
| encode:sloppy-windows-1252 | 65,264 |
| apply:decode_inconsistent_utf8 | 64,612 |
| transcode:restore_byte_a0 | 28,610 |
| encode:latin-1 | 516 |
| apply:remove_control_chars | 7 |
| apply:fix_line_breaks | 6 |
| apply:fix_character_width | 3 |
| apply:unescape_html | 2 |
| transcode:replace_lossy_sequences | 1 |
| decode:windows-1252 | 1 |
| apply:fix_latin_ligatures | 1 |

Examples per fix (text => ftfy output):

- `apply:decode_inconsistent_utf8`
  - `train#0 row 61: uted at her from behind, â€œBe careful not to touch it!â€ An  =>  uted at her from behind, "Be careful not to touch it!†A`
  - `train#0 row 75: omed her with a friendly â€œhiâ€ and the deer said â€œhelloâ  =>  omed her with a friendly "hi†and the deer said "helloâ€`
  - `train#0 row 77: e was.\n\nJimmy exclaimed, â€œWow, that mouse is so flexible!   =>  e was.\n\nJimmy exclaimed, "Wow, that mouse is so flexibl`
- `apply:uncurl_quotes`
  - `train#0 row 61: uted at her from behind, â€œBe careful not to touch it!â€ An  =>  uted at her from behind, "Be careful not to touch it!†A`
  - `train#0 row 69: ughty. She took her daddyâ€™s tie and put it in the dirt. It  =>  ughty. She took her daddy's tie and put it in the dirt.`
  - `train#0 row 75: omed her with a friendly â€œhiâ€ and the deer said â€œhelloâ  =>  omed her with a friendly "hi†and the deer said "helloâ€`
- `decode:utf-8`
  - `train#0 row 69: ughty. She took her daddyâ€™s tie and put it in the dirt. It  =>  ughty. She took her daddy's tie and put it in the dirt.`
  - `train#0 row 88: d heavy, but the boy didnâ€™t mind. He held on tightly and r  =>  d heavy, but the boy didn't mind. He held on tightly an`
  - `train#0 row 90: Lizzie, said to the car, â€œLetâ€™s go! Letâ€™s speed!â€ But  =>  Lizzie, said to the car, "Let's go! Let's speed!†But th`
- `encode:sloppy-windows-1252`
  - `train#0 row 69: ughty. She took her daddyâ€™s tie and put it in the dirt. It  =>  ughty. She took her daddy's tie and put it in the dirt.`
  - `train#0 row 88: d heavy, but the boy didnâ€™t mind. He held on tightly and r  =>  d heavy, but the boy didn't mind. He held on tightly an`
  - `train#0 row 90: Lizzie, said to the car, â€œLetâ€™s go! Letâ€™s speed!â€ But  =>  Lizzie, said to the car, "Let's go! Let's speed!†But th`
- `transcode:restore_byte_a0`
  - `train#0 row 90: Lizzie, said to the car, â€œLetâ€™s go! Letâ€™s speed!â€ But  =>  Lizzie, said to the car, "Let's go! Let's speed!†But th`
  - `train#0 row 125: a mean look on his face. â€œMommy,â€ John said, scared.\n\nThe  =>  a mean look on his face. "Mommy,†John said, scared.\n\nTh`
  - `train#0 row 134: b on the front. He said, â€œAmy, can you open this box? It m  =>  b on the front. He said, "Amy, can you open this box? I`
- `encode:latin-1`
  - `train#0 row 2009:  and the bird said yes.\n\nÂ«Do you want some jam?Â» said the   =>   and the bird said yes.\n\n«Do you want some jam?» said t`
  - `train#0 row 2159:  his car on the floor.\n\n"Â¡Mira mi muÃ±eca, es bonita y suav  =>   his car on the floor.\n\n"¡Mira mi muñeca, es bonita y s`
  - `train#0 row 3966: ked off to the nearby cafÃ©.  =>  ked off to the nearby café.`
- `transcode:replace_lossy_sequences`
  - `train#0 row 46463: o and play with. He said â€œHello, can we be friendsâ€? But   =>  o and play with. He said "Hello, can we be friends� But`
- `apply:fix_line_breaks`
  - `train#0 row 242656:  loved to swing together.â€©  =>   loved to swing together.\n`
  - `train#0 row 293458:  loved to swing together.â€©  =>   loved to swing together.\n`
  - `train#0 row 319292:  with something. He askedâ€¨ mommy, â€œCan I help you?â€ Mom  =>   with something. He asked\n mommy, "Can I help you?†Momm`
- `apply:remove_control_chars`
  - `train#0 row 476019: or and rummaged inside.\n\nï»¿Suddenly, he found it! A frighte  =>  or and rummaged inside.\n\nSuddenly, he found it! A frigh`
  - `train-00001-of-00004-5852b56a2bd28fd9.parquet#1 row 186991:  wished her prune away.  ï»¿ï»¿  =>   wished her prune away.  `
  - `train-00001-of-00004-5852b56a2bd28fd9.parquet#1 row 283662: Sarah stayed close. Sarahâ€™s parents smiled and remarked th  =>  Sarah stayed close. Sarah's parents smiled and remarked`
- `decode:windows-1252`
  - `train-00001-of-00004-5852b56a2bd28fd9.parquet#1 row 230813: hen Joe saw something heÂ’d never seen before: a big bunch o  =>  hen Joe saw something heÂ'd never seen before: a big bu`
- `apply:fix_character_width`
  - `train-00002-of-00004-a26307300439e943.parquet#2 row 127942: ocks and mud in the waterï¼Œand even used logs to block it.   =>  ocks and mud in the water,and even used logs to block i`
  - `train-00002-of-00004-a26307300439e943.parquet#2 row 390542: e was named Emily.\nå·´æ©å’Œè‰¾ç±³èŽ‰å…©å…’ç«¥åœ¨ä¸€å€‹çŽ‰ç±³  =>  e was named Emily.\nå·´æ©å'Œè‰¾ç±³èމ兩å…'童在一個玉米ç"°è£¡åº¦é`
  - `train-00003-of-00004-d243063613e5a057.parquet#3 row 309079: y their dinner after all.ã€€ \n\nThe rat was a sign of bad luc  =>  y their dinner after all.  \n\nThe rat was a sign of bad `
- `apply:unescape_html`
  - `train-00002-of-00004-a26307300439e943.parquet#2 row 493765: f saying goodbye. \n\nJames&rsquo;s eyes filled with tears, bu  =>  f saying goodbye. \n\nJames's eyes filled with tears, but`
  - `train-00003-of-00004-d243063613e5a057.parquet#3 row 451768:  waved as May drove away.&nbsp;  =>   waved as May drove away. `
- `apply:fix_latin_ligatures`
  - `train-00003-of-00004-d243063613e5a057.parquet#3 row 4172: my was watching his bird ï¬‚y in the meadow. He saw the bird  =>  my was watching his bird fly in the meadow. He saw the `

## Non-ASCII characters (top 50, raw data, total occurrences)

`â`(U+00E2):763,623 `€`(U+20AC):763,586 `œ`(U+0153):273,150 `™`(U+2122):197,044 `“`(U+201C):10,772 `”`(U+201D):4,595 `˜`(U+02DC):3,202 `¦`(U+00A6):1,161 `Ã`(U+00C3):832 `©`(U+00A9):618 `Â`(U+00C2):377 `­`(U+00AD):142 ` `(U+00A0):113 `´`(U+00B4):106 `±`(U+00B1):95 `‹`(U+2039):77 `Š`(U+0160):56 `¢`(U+00A2):53 `³`(U+00B3):44 `‚`(U+201A):43 `¬`(U+00AC):36 `‰`(U+2030):30 `¿`(U+00BF):28 `å`(U+00E5):23 `ï`(U+00EF):22 `ç`(U+00E7):21 `Ä`(U+00C4):19 `¡`(U+00A1):17 `„`(U+201E):17 `»`(U+00BB):16 `Ž`(U+017D):15 `á`(U+00E1):14 `¨`(U+00A8):13 `ˆ`(U+02C6):12 `ª`(U+00AA):12 `’`(U+2019):11 `è`(U+00E8):11 `ä`(U+00E4):11 `ð`(U+00F0):10 `Ÿ`(U+0178):10 `Œ`(U+0152):10 `Å`(U+00C5):10 `æ`(U+00E6):10 `•`(U+2022):8 `¯`(U+00AF):8 `£`(U+00A3):8 `«`(U+00AB):7 `…`(U+2026):7 `ž`(U+017E):7 `‡`(U+2021):7

### After cleaning (top 50)

`–`(U+2013):10,240 `—`(U+2014):4,436 `…`(U+2026):1,120 `é`(U+00E9):636 `´`(U+00B4):120 `ñ`(U+00F1):60 `á`(U+00E1):36 `ó`(U+00F3):32 `è`(U+00E8):20 `Ä`(U+00C4):20 `ï`(U+00EF):16 `­`(U+00AD):16 `¿`(U+00BF):12 `£`(U+00A3):8 `¡`(U+00A1):8 `í`(U+00ED):8 `â`(U+00E2):8 `¤`(U+00A4):8 `¸`(U+00B8):8 `ê`(U+00EA):8 `―`(U+2015):8 `ɪ`(U+026A):8 `ᴅ`(U+1D05):8 `ᴇ`(U+1D07):8 `ʜ`(U+029C):8 `ᴢ`(U+1D22):8 `Ê`(U+00CA):8 `‪`(U+202A):8 `‎`(U+200E):8 `¢`(U+00A2):4 `ð`(U+00F0):4 `−`(U+2212):4 `‒`(U+2012):4 `‑`(U+2011):4 `¬`(U+00AC):4 `à`(U+00E0):4 `œ`(U+0153):4 `›`(U+203A):4 `Ò`(U+00D2):4 `ᴄ`(U+1D04):4 `ᴀ`(U+1D00):4 `‡`(U+2021):4 `ᴡ`(U+1D21):4 `™`(U+2122):4 `ú`(U+00FA):4

## Examples (raw data)

- **space before newline**
  - `train#0 row 51: He wanted to weigh himself with a spoon. \n\nBilly gathered his spoon and measured h`
  - `train#0 row 52: l giggled and said: "That was so silly!" \n\nJack laughed and said: "Let's try the b`
  - `train#0 row 53:  the boat and go for a ride on the lake. \n\nThe boy took the boat out on the lake a`
- **exact duplicate (2nd+ copy, train+val)**
  - `train#0 row 33813: copy of train#0 row 33810: `
  - `train#0 row 33814: copy of train#0 row 33810: `
  - `train#0 row 33815: copy of train#0 row 33810: `
- **leftover 'a-euro' (U+00E2 U+20AC)**
  - `train#0 row 61: nly a voice shouted at her from behind, â€œBe careful not to touch it!â€ Annie jum`
  - `train#0 row 69: mething very naughty. She took her daddyâ€™s tie and put it in the dirt. It began `
  - `train#0 row 75: e squirrel welcomed her with a friendly â€œhiâ€ and the deer said â€œhelloâ€. The `
- **ftfy would change the text**
  - `train#0 row 61: uted at her from behind, â€œBe careful not to touch it!â€ An  =>  uted at her from behind, "Be careful not to touch it!†A`
  - `train#0 row 69: ughty. She took her daddyâ€™s tie and put it in the dirt. It  =>  ughty. She took her daddy's tie and put it in the dirt.`
  - `train#0 row 75: omed her with a friendly â€œhiâ€ and the deer said â€œhelloâ  =>  omed her with a friendly "hi†and the deer said "helloâ€`
- **mojibake (ftfy encode/decode fix)**
  - `train#0 row 69: ughty. She took her daddyâ€™s tie and put it in the dirt. It  =>  ughty. She took her daddy's tie and put it in the dirt.`
  - `train#0 row 88: d heavy, but the boy didnâ€™t mind. He held on tightly and r  =>  d heavy, but the boy didn't mind. He held on tightly an`
  - `train#0 row 90: Lizzie, said to the car, â€œLetâ€™s go! Letâ€™s speed!â€ But  =>  Lizzie, said to the car, "Let's go! Let's speed!†But th`
- **'The end' trailer line**
  - `train#0 row 73: an off and played their favourite game. \n\nThe End.`
  - `train#0 row 76:  the yummiest cake she had ever tasted. \n\nThe end.`
  - `train#0 row 77: He realized he would never see it again.\n\nThe end.`
- **TAG ONLY: dark-content keyword (death/gun/wine/...) [est. x3 sample]**
  - `train#0 row 60: k was feeling a bit sad. He wanted some wine but he didn't have any. He walked up to`
  - `train#0 row 165: smiled and went away. \n\nThe little bird died soon after, alone in the pile of ash wi`
  - `train#0 row 465: ed the eraser, but it was all black and dead. \n\nAll of the eraser's friends were sad`
- **cut off (no closing punctuation)**
  - `train#0 row 95: ...ummy. Now let's put it in a bag until we get home."\n\nThe End`
  - `train#0 row 98: ...they arrived at the kitty's house. They said goodbye to each`
  - `train#0 row 107: ...k to the shore with lots of great memories of the island. He`
- **doubled word (the the) [est. x3 sample]**
  - `train#0 row 1083: t do anything else.\n\nOne day, the clown had had enough of being so silly. He decided he`
  - `train#0 row 1800: d grow more and more angry. One day, he had had enough. He grabbed a big clock from the`
  - `train#0 row 2412: a time, there was a little rabbit named Bun Bun. Bun Bun woke up one morning and saw th`
- **run of 2+ spaces [est. x3 sample]**
  - `train#0 row 63: in a tree. \n"What's that?" he asked Bob.    \n\nBob smiled and said, "That's a Crow. L`
  - `train#0 row 141: €œLook, Jack, our plan was successful!â€  Little Jack smiled with happiness.  They`
  - `train#0 row 450: earth, thanking it for the original bow.  \n\nThe little girl's bows were seen by ev`
- **doubled/odd punctuation (.. !". ,,) [est. x3 sample]**
  - `train#0 row 66: ical stove! I can grant you three wishes!". \n\nElla was baffled. But she was also ex`
  - `train#0 row 99:  If nobody takes it, you two can keep it!". \n\nJohn and Sarah were so cheerful and e`
  - `train#0 row 132: this is the best cake I have ever tasted!". His mummy smiled and said: "I am so gla`
- **odd number of straight double quotes**
  - `train#0 row 61: ank you Wilbur, I will mind your advice."\nWilbur smiled back and replied, â€œTha`
  - `train#0 row 96: and fish."\n\nThe farmer smiled and said, "That sounds like a wonderful idea. Let'`
  - `train#0 row 121: can see it every morning when I wake up!"`
- **validation story also in train**
  - `validation#4 row 89: Once upon a time, there was a little girl named Lily. She loved to skip and play`
  - `validation#4 row 90: Once upon a time, there was a woman named Lily. She loved to go for walks in the`
  - `validation#4 row 91: Once upon a time, there was a little girl named Lily. She loved to eat cereal fo`
- **script-format lines (Mom: "...")**
  - `train#0 row 199: ppy that she jumped up with excitement!\n\nLucy: "Look at the beautiful clouds! I wish I c`
  - `train#0 row 335: nd she spotted a jet flying in the sky.\n\nMolly: "Daddy, can I fly in a jet?"\n\nDad: "Of co`
  - `train#0 row 1709:  as she saw a big tree in front of her.\n\nLucy: "Oh no! The tree is going to fall on me!"`
- **meta phrasing (The bad/good ending, payoff, foreshadow) [est. x3 sample]**
  - `train#0 row 2205: ed to leave her bedroom. Unfortunately, the bad ending is that Lily was too scared to get help`
  - `train#0 row 3900: n. Anna never forgot the evil witch and the bad ending that she caused.`
  - `train#0 row 6420: night not knowing where they could go.\n\nThe bad ending is that John never accepted the father `
- **missing space (Mommy,what / andMaria) [est. x3 sample]**
  - `train#0 row 8367: ge man with a box of paint cans. He was thePainter. \n\nTom didn't know what to make of this`
  - `train#0 row 13893:  garden.\n\nOne day, Susie was in the garden,when she heard a surprising sound coming f`
  - `train#0 row 14031: an for his advice, and asked him for a hug.The old man happily agreed.\n\nRose and Fluf`
- **'As an AI' / refusal text [est. x3 sample]**
  - `train#0 row 12330: t about to agree when the waiter said, "I'm sorry, but that is only for special people. You tw`
  - `train#0 row 12738: d play with me tomorrow?" asked Lily.\n\n"I'm sorry, but I can't. I have to go to work," said th`
  - `train#0 row 19737:  princess."\n\nThe lady smiles and says, "I'm sorry, but we don't sell diamonds here. This is a `
- **meta lines (Words:, Summary:, Features:, ...) [est. x3 sample]**
  - `train#0 row 111: ed it together with the other children. \n\nMoral: Sharing brings people closer together a`
  - `train#0 row 3804:  fence! We should have seen it earlier".\n\nMoral: It is important to take time and look c`
  - `train#0 row 8895: t successful person in her neighborhood.\n\nMoral: Success isn't always about money; often`
- **repeated sentence (>=3x, >=6 words) [est. x3 sample]**
  - `train#0 row 8007: x3: The big boy did not listen.`
  - `train#0 row 9495: x5: They clap and hit, clap and hit, clap and hit.`
  - `train#0 row 14202: x3: She wanted to touch the rainbow.`
- **capitalised 'True' mid-sentence (name/adjective bug) [est. x3 sample]**
  - `train#0 row 966:  turn it on. The robot says, "Hello, I am True. I am your friend. I can do many things`
  - `train#0 row 6180: ll town, there was a mysterious box named True. True was very special because it could`
  - `train#0 row 7536: shed him around. \n\nLily knew this was not True. She knew it was wrong to be mean to so`
- **3+ newlines**
  - `train#0 row 429: emories they made while swinging on it. \n\n\nThe End.`
  - `train#0 row 589:  keep in his sack for a very long time. \n\n\nEnd of Story.`
  - `train#0 row 1148: , jumping up and down on her new couch. \n\n\nThe end.`
- **stray U+00C2/U+00C3 (other mojibake)**
  - `train#0 row 2009:  it had any jam and the bird said yes.\n\nÂ«Do you want some jam?Â» said the bird.\n\n`
  - `train#0 row 2159: n says, zooming his car on the floor.\n\n"Â¡Mira mi muÃ±eca, es bonita y suave!" Lil`
  - `train#0 row 3966: !" and they walked off to the nearby cafÃ©.`
- **very long (>800 words)**
  - `train#0 row 710: 837 words: Sara was a smart girl who liked to read books and learn new `
  - `train#0 row 8179: 878 words: Tom and Lily were twins who liked to play with blocks. They `
  - `train#0 row 12219: 806 words: Tom and Lily are friends who like to play outside. They have`
- **starts lowercase / odd start**
  - `train#0 row 15666: -\nOnce upon a time there was a large thumb. This thumb belon`
  - `train#0 row 31164: â€œCan I play with that toy?â€ asked Sarah as she pointed to`
  - `train#0 row 31722: 1. One day, a wealthy guard went out for a walk. When he cam`
- **several stories or numbering**
  - `train#0 row 1801:  excitedly. He smiled and whispered: â€œOnce upon a time there was a brave knigh`
  - `train#0 row 12146: story about a brown bear.\n\nMommy said, "Once upon a time, there was a brown bear`
  - `train#0 row 25735: dma smiled and said, "Of course, I can. Once upon a time, there was a little gir`
- **very short (<20 words)**
  - `train#0 row 33810: `
  - `train#0 row 33813: `
  - `train#0 row 33814: `
- **mostly non-English / non-Latin [est. x3 sample]**
  - `train#0 row 33810: `
  - `train#0 row 33813: `
  - `train#0 row 33816: `
- **stray U+00C2 (nbsp mojibake)**
  - `train#0 row 2009:  it had any jam and the bird said yes.\n\nÂ«Do you want some jam?Â» said the bird.\n`
  - `train#0 row 2159: n says, zooming his car on the floor.\n\n"Â¡Mira mi muÃ±eca, es bonita y suave!" Li`
  - `train#0 row 15553: Â \nOnce upon a time, there was a modern p`
- **unicode/invisible space**
  - `train#0 row 15553: Â \nOnce upon a time, there was a modern pr`
  - `train#0 row 49909:  the spider construct its huge cobweb. Â At the end of the day, there it was: a m`
  - `train#0 row 52666: elicious pastries. Her mum said to her,Â "Remember to be polite when you are choo`
- **divider lines (---, ***, ###)**
  - `train#0 row 78300: racelet to the woman when she was done.\n\n*****`
  - `train#0 row 78395: hat would be great fun and she smiled. \n\n####`
  - `train#0 row 92358:  there are many other ways to write it.\n\n---\n\nBee and Ant were friends. They liked to`
- **tab**
  - `train#0 row 24073:  smiled and said she would be happy to.\n	\nSo Carrie used her magical hands and cr`
  - `train#0 row 45458: spread across his face. He had done it. 	The brothers were happy and they laughed`
  - `train#0 row 427890: done something wrong and he felt guilty.	\n\nHe didn't want to talk to anyone, so h`
- **html tag (<br> ...)**
  - `train#0 row 163932: with a bit of effort and imagination. \n\n<End of Story>`
  - `train#0 row 409399: showed it to him.\n\nDad smiled and said, <i>"This coin could lead you on an adventur`
  - `train#0 row 511890:  door. \n\n"Wait James," his mom called, "<James>, you have to wear your shoes"\n\nJames st`
- **shouting caps (6+ all-caps words in a row) [est. x3 sample]**
  - `train#0 row 14316: NG?" Mom yells. "YOU ARE MAKING A MESS! AND YOU ARE EATING ALL THE SUGAR! THAT IS VERY BAD! YOU WILL GET SI`
  - `train#0 row 40830: written in big letters. The note said, "RING THE BELL WHEN YOU FEEL LIKE IT".\n\nTom was so excited! He rang the be`
  - `train-00001-of-00004-5852b56a2bd28fd9.parquet#1 row 57825: written in big letters. The note said, "RING THE BELL WHEN YOU FEEL LIKE IT".\n\nTom was so excited! He rang the be`
- **url or email [est. x3 sample]**
  - `train#0 row 212979: "See, nothing to be embarrassed about!" http://www.grammarly.com/blog/embarrassment/`
  - `train#0 row 367848: y and continued on his quest.\n\nCredits:\nhttps://www.freewritingexercises.net/kid-friendl`
- **html entity (&amp; &#39; ...)**
  - `train-00001-of-00004-5852b56a2bd28fd9.parquet#1 row 483655:  Lydia never had to eat broccoli again! &npsp;`
  - `train-00002-of-00004-a26307300439e943.parquet#2 row 493765: g was his way of saying goodbye. \n\nJames&rsquo;s eyes filled with tears, but he was hap`
  - `train-00003-of-00004-d243063613e5a057.parquet#3 row 101352:  Lydia never had to eat broccoli again! &npsp;`

## Before / after pairs for repaired stories (changed text around the first difference)

1. train#0 row 388 (4 edits): `'rl named Sue. One day Sueâ€™s mommy gave her a s'` => `"rl named Sue. One day Sue's mommy gave her a s"`
2. train#0 row 1552 (4 edits): `' said, "Let me help you". \n\nThe bird grabbed t'` => `' said, "Let me help you".\n\nThe bird grabbed t'`
3. train#0 row 3880 (15 edits): `'a small critter and said â€œHello. Who are you?â'` => `'a small critter and said "Hello. Who are you?"'`
4. train#0 row 4656 (4 edits): `'him and came running out. \n\n"Paul what is wron'` => `'him and came running out.\n\n"Paul what is wron'`
5. train#0 row 5432 (1 edits): `'said "Let\'s take a spin!". She was a bit scare'` => `'said "Let\'s take a spin!" She was a bit scare'`
6. train#0 row 8924 (3 edits): `'rom ear to ear and said, â€œYum!â€\n\nBut then he '` => `'rom ear to ear and said, "Yum!"\n\nBut then he l'`
7. train#0 row 12416 (2 edits): `'with a special surprise?".\n\nLizzy and Jack sta'` => `'with a special surprise?"\n\nLizzy and Jack sta'`
8. train#0 row 13968 (7 edits): `'to the 3 year old child, â€œThat was a very big '` => `'to the 3 year old child, "That was a very big '`
9. train#0 row 22892 (5 edits): `'an do it. I\'m too tired!". \n\nBut Jack said: "We'` => `'an do it. I\'m too tired!"\n\nBut Jack said: "We'`
10. train#0 row 23668 (20 edits): `'s and shoes and set off.\n \nWhen he reached the'` => `'s and shoes and set off.\n\nWhen he reached the'`

## Examples after cleaning (what is still flagged)

- **TAG ONLY: dark-content keyword (death/gun/wine/...) [est. x3 sample]**
  - `train#0 row 60: k was feeling a bit sad. He wanted some wine but he didn't have any. He walked up to`
  - `train#0 row 480: a tree in the yard. The leaves were all dead. They weren't moving like when the wind`
  - `train#0 row 1092: Rob excitedly took aim with his bow and shot an arrow at the moon. The arrow flew so`
- **doubled word (the the) [est. x3 sample]**
  - `train#0 row 1800: d grow more and more angry. One day, he had had enough. He grabbed a big clock from the`
  - `train#0 row 1896:  over to grab it, but Mum stopped him. "No no, Jack. It's filthy," Mum said.\n\nJack wa`
  - `train#0 row 2412: a time, there was a little rabbit named Bun Bun. Bun Bun woke up one morning and saw th`
- **script-format lines (Mom: "...")**
  - `train#0 row 4612: ed her mother if they could get closer.\n\nMother: "That goose looks very nice! Let's go and`
  - `train#0 row 4988: k's sweater, so one day, she asked him:\n\nSusie: "Jack, can I have your sweater?"\n\nJack: "`
  - `train#0 row 5040:  park and wanted to take a closer look.\n\nLily: "Look Jack, there's a bookcase!"\n\nJack: "`
- **odd number of straight double quotes**
  - `train#0 row 124: nk this pin has a magical zipping power!"\n\nJune and Mel enjoyed their newfound d`
  - `train#0 row 4400: Pete! Now let's get up and get some rest".`
  - `train#0 row 4768: red around the room and was not happy.\n\n"You must put all of your pieces away in`
- **'As an AI' / refusal text [est. x3 sample]**
  - `train#0 row 34464:  in the garden?"\n\n"No, Lily, you can't. I'm sorry, but it is not safe. Maybe tomorrow, if the `
  - `train#0 row 39624: om and Sue said.\n\nMom smiled and said, "I'm sorry, but we don't have any more blocks. You have`
  - `train#0 row 42948: ly thought for a moment and then said, "I'm sorry, but I need my phone back now." Timmy said, `
- **repeated sentence (>=3x, >=6 words) [est. x3 sample]**
  - `train#0 row 55044: x3: She took another match and lit it too.`
  - `train#0 row 113268: x3: They said, "Thank you!" and smiled.`
  - `train#0 row 119160: x3: She wanted to do it by herself.`
- **meta phrasing (The bad/good ending, payoff, foreshadow) [est. x3 sample]**
  - `train#0 row 84708: old man in the park.\n\nThe girl had been foreshadowed. Even though the old man's words had `
  - `train#0 row 118692: y's gaze wasn't just excitement, it was foreshadowing what was to come.`
  - `train#0 row 327144: ok the images on the walls of the cave, foreshadowing what would eventually be her demise.`
- **several stories or numbering**
  - `train#0 row 84464: r old child.\n\nOne night, the toy said, "Once upon a time, there was a prince who`
  - `train#0 row 113544: minutes, she told a story to the doll. "Once upon a time, there was a little boy`
  - `train#0 row 134220: he old woman. "Let me tell you a story. Once upon a time there was a brave girl `
- **doubled/odd punctuation (.. !". ,,) [est. x3 sample]**
  - `train#0 row 310020: od there, glaring at the team.\n\n"Uh oh...," said Jenny.\n\nBig Joe angrily took the `
  - `train-00001-of-00004-5852b56a2bd28fd9.parquet#1 row 302280: g orange.\n\nJoe went around the house and.,"Wow!" he said. Everywhere he looked, he`
  - `train-00002-of-00004-a26307300439e943.parquet#2 row 461040: d chocolate. And pie. And pudding. And...," Lily said.\n\n"Wow, you have a lot of fo`
- **missing space (Mommy,what / andMaria) [est. x3 sample]**
  - `train-00003-of-00004-d243063613e5a057.parquet#3 row 226248: Once upon aTime, Little Jonny wanted a new toy. He aske`
  - `train-00003-of-00004-d243063613e5a057.parquet#3 row 325176: etter.\n\nAfter a few days of practice, Ben'srod cast got much more better. He was so ha`
  - `train-00003-of-00004-d243063613e5a057.parquet#3 row 359772: She looked at the bottle and asked, "What'swine?"\n\nDad smiled. "It's a drink, sweethear`
- **shouting caps (6+ all-caps words in a row) [est. x3 sample]**
  - `train#0 row 14316: NG?" Mom yells. "YOU ARE MAKING A MESS! AND YOU ARE EATING ALL THE SUGAR! THAT IS VERY BAD! YOU WILL GET SI`
- **unicode/invisible space**
  - `train-00003-of-00004-d243063613e5a057.parquet#3 row 256504:  started to cry.\n\nHer mom came over and‪‎ comforted‪‎ her. Emma felt better for a`

## Decisions and caveats

- ftfy 6.3.1, default settings. uncurl_quotes=True: "donâ€™t" becomes `don't` (straight apostrophe). Ordinary stories already use straight quotes, so curly ones would be a second spelling.
- ftfy alone is not enough: about half of the 'â€' stories have a closing quote whose last byte was lost ("â€" + space). ftfy turns that into a dagger. clean.py repairs it to a straight double quote first.
- Trailing spaces before a newline are in 35% of stories (" \n\n"). They are stripped; this is whitespace only.
- A final 'The End' line (3%) is stripped, not the story dropped. Stories that still do not end in punctuation are dropped as cut off.
- Exact duplicates (15%, one story has 230 copies) are removed by `clean.dedup`, keeping the first copy. 6,601 validation stories (30% of validation) also occur in train: the validation loss is optimistic until they are removed from one side.
- Kept on purpose: script-format lines (Mom: "..."), dark-content keywords (tag only; count above is from a narrow keyword list and a 1-in-3 sample, so smaller than the readers' 4%).
- Garbled sentences (~2%) cannot be caught by rules. `ppl_filter.py` flags the stories with the worst per-token loss under a trained checkpoint (tested on a tiny random model only). Caveats: it also removes rare-but-fine stories (unusual names, long dialogue, rare words), and it interacts with the curriculum difficulty score, because it removes exactly the hardest stories. Read a sample of the flagged stories (and of stories just below the cutoff) before using it.
