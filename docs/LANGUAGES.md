# Language coverage

Detection uses shared patterns. Candidate generation and acoustic selection have separate language requirements. The demo offers English, Spanish and Russian.

| Language | Text coverage exercised by tests | Acoustic coverage |
| --- | --- | --- |
| English (`en`) | Multiple number classes, English post-processing and digit variants | `eng` adapter, measured on [LibriTTS and LJ Speech](benchmarks/public-audio.md) |
| Spanish (`es`) | Cardinal and currency examples, Spanish digit words | `spa` mapped, accuracy unmeasured |
| Russian (`ru`) | Cardinal examples, Russian digit words | `rus` mapped, accuracy unmeasured |
| French, German | Cardinal examples in candidate and pipeline tests | Two-letter inputs have no MMS mapping |
| Italian, Portuguese, Dutch, Polish, Swedish | Cardinal candidate examples | Two-letter inputs have no MMS mapping |

The scorer also accepts three-letter MMS codes directly. A matching adapter and useful candidate vocabulary are both needed. Digit-by-digit words have explicit tables for English, Spanish and Russian. Other languages currently inherit English digit words in those alternatives. Currency conventions, date order and localized punctuation need language-specific validation.

NeMo grammar availability depends on the installed backend and language. NeMo can return partially verbalized numbers such as French “4 deux.” The normalizer drops these from the spoken candidates and prefers the standard rule spelling for cardinals. A failed grammar load falls back to rule-based candidates. For reproducible backend comparisons, record which grammar loaded.

On this CPU the optional Swedish grammar was still compiling after 20 minutes on a cold start. The Swedish cardinal test passed with num2words. Use the num2words backend for a quick Swedish text-only run.
