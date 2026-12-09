# Five failures of the BiLSTM, explained

The BiLSTM gets 3,185 of the 93,180 test words wrong (3.4%). `python -m src.failures`
lists them all in `results/failures_bilstm.tsv`, with a category, the model's confidence and
how often the word appeared in training.

| Category (automatic) | Share of mistakes |
|---|---|
| Word ending (grammar) | 64% |
| Capitalised word (name, foreign word, sentence start) | 23% |
| Inside the word (vocabulary) | 13% |

13% of the wrong words never appeared in training (50% with the small first dataset).
29% of the mistakes were made with at least 90% confidence.

## 1. Seimą → Šeimą (a name became an ordinary word)

> Telšių vienmandatėje rinkimų apygardoje į LR **Seimą** kandidatuoja 10 asmenų …

*Seimą* (the parliament) and *šeimą* (family) are both real words. We lowercase every input
before the model sees it, so it never saw the capital S that marks the name.
**Fix:** add an "uppercase" flag for each character as an extra input.

## 2. yra nustatę → nustatė (perfect tense became past tense)

> Mokslininkai yra **nustatę**, kad tokia priklausomybė egzistuoja …

After *yra* ("have") the participle *nustatę* is needed. In the training corpus *nustatė*
appears 397 times and *nustatę* 16 times, so frequency beat the grammatical cue.

## 3. viena linija → vieną liniją (subject became object)

> … kur atsijungė dar **viena linija**.

The model changed both words together, so it learned that adjective and noun agree. But
Lithuanian word order is free: here the noun after the verb is the subject, and the model
treated it as the object.

## 4. Apple → Applė, demo → dėmo (foreign words)

> … buvo parduodama už 999.9 dolerių arba 799.9 eurų, brangiausia leidžiama kaina **Apple** kataloge.

*Apple* appeared 34 times in training, but the model decides letter by letter, and *-lė* is a very
common Lithuanian ending (*gėlė*, *pelė*). It cannot tell that a word is foreign.
**Fix:** leave words that look foreign unchanged, or train on more text mixing languages.

## 5. papraše → paprašė (the test data was wrong)

> … jiedu susipažino su Liamu ir **papraše** jo demo kasetės.

The original sentence has a typo: the correct form is *paprašė*, which the model wrote. It is
counted as a mistake. Real text contains such typos, so our measured accuracy slightly
underestimates the true accuracy. We did not remove these cases.
