| label | checked | correct (y) | fixed (n) | dropped (u) | wrong or unsure (test-set label-noise rate) |
|---|--:|--:|--:|--:|--:|
| corner | 40 | 24 | 1 | 15 | 40% |
| freekick | 40 | 28 | 1 | 11 | 30% |
| gattempts | 40 | 24 | 1 | 15 | 40% |
| goal | 40 | 15 | 9 | 16 | 62% |
| offside | 40 | 40 | 0 | 0 | 0% |
| penalty | 40 | 31 | 6 | 3 | 22% |
| redcard | 40 | 35 | 0 | 5 | 12% |
| spectator | 40 | 40 | 0 | 0 | 0% |
| yellowcard | 40 | 36 | 0 | 4 | 10% |
| **total** | 360 | 273 | 18 | 69 | 24% |

Fixes (dataset label -> your label):

- goal -> gattempts: 9
- penalty -> gattempts: 4
- penalty -> goal: 2
- corner -> gattempts: 1
- freekick -> gattempts: 1
- gattempts -> goal: 1
