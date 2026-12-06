# Language coverage

Detection uses shared patterns. Candidate generation and acoustic selection have separate language requirements. The demo offers English, Spanish and Russian.

| Language | Text coverage exercised by tests | Acoustic coverage |
| --- | --- | --- |
| English (`en`) | Multiple number classes, English post-processing and digit variants | `eng` adapter, measured on the bundled manifests |
| Spanish (`es`) | Cardinal and currency examples, Spanish digit words | `spa` mapped, accuracy unmeasured |
| Russian (`ru`) | Cardinal examples, Russian digit words | `rus` mapped, accuracy unmeasured |
| French, German | Cardinal examples in candidate and pipeline tests | Two-letter inputs have no MMS mapping |
| Italian, Portuguese, Dutch, Polish, Swedish | Cardinal candidate examples | Two-letter inputs have no MMS mapping |

The scorer also accepts three-letter MMS codes directly. A matching adapter and useful candidate vocabulary are both needed. Digit-by-digit words have explicit tables for English, Spanish and Russian. Other languages currently inherit English digit words in those alternatives. Currency conventions, date order and localized punctuation need language-specific validation.

NeMo grammar availability depends on the installed backend and language. A failed grammar load falls back to rule-based candidates. For reproducible backend comparisons, record which grammar loaded.
