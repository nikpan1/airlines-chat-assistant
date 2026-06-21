# Scenariusz prezentacji POC - gotowe prompty

Ten plik zawiera gotowe prompty do wpisania w czacie aplikacji.
Kazdy krok pokazuje inny feature techniczny RAG.

## Jak uzywac podczas demo

1. Uruchom aplikacje i upewnij sie, ze indeks jest zbudowany.
2. Wpisuj prompty po kolei (nie czysc historii tam, gdzie zaznaczono multi-turn).
3. Po kazdej odpowiedzi rozwin sekcje `Cytowania` i skomentuj zrodla.

## Prompty demo (kolejnosc rekomendowana)

### 1) Baseline RAG + cytowania

**Prompt:**

`Jakie sa zasady bagazu podrecznego w Ryanair?`

**Co pokazujesz:**
- odpowiedz oparta o dokumenty, nie o halucynacje,
- cytowania ze `source`, `source_url`, `score`,
- praktyczna wartosc: odpowiedz + audytowalnosc.

---

### 2) Routing po linii lotniczej

**Prompt:**

`Co mowi Lufthansa o bagazu podrecznym?`

**Co pokazujesz:**
- wykrywanie aktywnej linii z tresci pytania,
- filtr retrieval po metadanych `airline_name/airline`,
- etykiete w odpowiedzi: `Dotyczy linii: Lufthansa`.

---

### 3) Alias mapping (ta sama linia, inny zapis)

**Prompt:**

`wizzair - jakie sa limity bagazu rejestrowanego?`

**Co pokazujesz:**
- mapowanie aliasu `wizzair` -> `Wizz Air`,
- odpornosc na rozne warianty nazwy brandu,
- stabilnosc filtrowania po canonical airline.

---

### 4) Multi-turn: dziedziczenie kontekstu linii

**Prompt A:**

`Jak Ryanair podchodzi do kobiet w ciazy?`

**Prompt B (zaraz po A, bez nazwy linii):**

`A co po 28 tygodniu?`

**Co pokazujesz:**
- dziedziczenie aktywnej linii z historii rozmowy,
- query rewriting dla follow-up (`Dopytanie: ...`),
- brak potrzeby powtarzania nazwy linii przez usera.

---

### 5) Query expansion dla trudnego tematu medycznego

**Prompt:**

`Jak wyglada polityka Enter Air dla kobiet w ciazy?`

**Co pokazujesz:**
- automatyczne rozszerzenie zapytania o hasla typu `MEDIF`,
- lepszy recall bez zmiany UX,
- feature retrieval-first (nie tylko prompt engineering).

---

### 6) Guardrail: bez mieszania linii

**Prompt A:**

`Co mowi LOT o bagazu rejestrowanym?`

**Prompt B (po odpowiedzi A):**

`Porownaj to teraz z Lufthansa i podaj jedna wspolna zasade.`

**Co pokazujesz:**
- restrykcje system promptu: nie mieszamy faktow miedzy liniami,
- preferencje bezpiecznej odpowiedzi/fallback zamiast zgadywania,
- kontrola ryzyka merytorycznego.

---

### 7) Kontrolowany fallback

**Prompt:**

`Czy KLM pozwala na teleportacje bagazu?`

**Co pokazujesz:**
- fallback przy braku relewantnego kontekstu,
- spojnosc zachowania zamiast kreatywnego "wymyslania",
- sygnal do usera: nie mamy tego w regulaminach.

---

### 8) Tryb globalny (bez wskazania linii)

**Prompt:**

`Jakie sa ogolne zasady odprawy online?`

**Co pokazujesz:**
- brak aktywnej linii => retrieval globalny,
- inny tryb pracy pipeline niz route-to-airline,
- punkt wyjscia do rozmowy o kompromisie precision vs recall.

---

### 9) Cytowania po realnie uzytych chunkach

**Prompt:**

`Co KLM pisze o bagazu specjalnym i ponadwymiarowym?`

**Co pokazujesz:**
- cytowania budowane z chunkow uzytych do odpowiedzi,
- deduplikacje cytowan (zrodlo/sekcja),
- latwosc weryfikacji odpowiedzi przez odbiorce biznesowego.

## Szybki script narracji (30-60 sekund na krok)

- "Najpierw zobaczmy zwykly RAG: odpowiedz + cytowania."
- "Teraz routing po linii i filtrowanie po metadanych."
- "Tu widac aliasy i multi-turn inheritance, czyli mniej tarcia w UX."
- "W tym kroku dochodzi query rewrite/expansion pod retrieval."
- "Na koncu guardrails i fallback, czyli kontrola ryzyka halucynacji."

## Plan B (gdy pojedynczy prompt nie wyjdzie idealnie)

- Jesli odpowiedz jest zbyt ogolna: doprecyzuj temat (`bagaz rejestrowany`, `odprawa`, `MEDIF`).
- Jesli brak fallbacku: zadaj bardziej nieistniejace pytanie (`teleportacja`, `dron jako bagaz podreczny`).
- Jesli chcesz mocniej pokazac multi-turn: dodaj trzecie krotkie dopytanie, np. `A jakie dokumenty?`.
