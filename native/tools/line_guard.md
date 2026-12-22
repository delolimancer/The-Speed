# Why some lines are read twice

The CNN half of OneOCR's classifier and Latin recognizer runs on the card in float32. Its numbers differ from the
processor's in the last bits (up to 0.0004 %). The recurrent half is INT8 and picks its input scale anew for every line,
so such a difference can move a letter's score by some tenths. Where two letters were almost tied, the text changes.

`LAT_DIAG=<file>` makes the engine read every line both ways and note both (one line of text each: classes, columns, lead,
1, mean score on the card, on the processor, its threshold, same text, same acceptance, same direction, accepted).
22/12/2026, 247 pictures (comics, documents, scene text, screenshots), 3670 lines, no second reading:

| | changed | where |
|---|---|---|
| text | 13 | lead 0.001 to 0.048 |
| accepted or not | 1 | 0.0009 from the threshold |

So a line is read again on the processor, exactly as the original does, when its lead is under 0.3 or its mean score
within 0.05 of the threshold (about 6 % of the lines), and classified again when that was close (2 %). With this, no
letter differs from the original on those 247 pictures, nor on 194 others (32408 characters) not looked at before.

Japanese, Chinese and Korean lines need none of it: their CNN and recurrent layers stay on the processor, and the part on
the card, the output layer, is integer arithmetic that float32 holds exactly. (Their CNN on the card as well was tried: one
line in seven had to be read again, which cost more than it saved.)
