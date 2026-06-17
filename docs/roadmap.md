1. Specyfikacja Funkcjonalności
A. Interfejs Użytkownika (Frontend - Streamlit)
Okno konwersacji (Chat UI): Intuicyjny interfejs przypominający ChatGPT, obsługujący wieloturowe konwersacje.

Prezentacja źródeł (Citations): Pod każdą odpowiedzią asystenta wyświetlają się klikalne linki do źródeł lub rozwijane sekcje (np. st.expander w Streamlit), pokazujące fragment oryginalnego tekstu (np. "Źródło: Regulamin Ryanair - Sekcja 8. Bagaż").

Filtrowanie linii lotniczych (Opcjonalne): Checkboxy w pasku bocznym (sidebar) pozwalające zawęzić wyszukiwanie do konkretnych linii (np. tylko LOT i Wizz Air) w celu uniknięcia mieszania regulaminów przy ogólnych pytaniach.

Historia sesji: Zapamiętywanie kontekstu rozmowy w ramach bieżącej sesji przeglądarki (wykorzystanie st.session_state).

B. Pipeline Danych (Scraping i Wektoryzacja) - Must have
Web Scraper / Crawler: Skrypty pobierające regulaminy i sekcje FAQ dla 6 wskazanych linii lotniczych. Należy obsłużyć zarówno tekst ze stron HTML, jak i pliki PDF.

Data Cleaning & Chunking: Czyszczenie tekstu z elementów nawigacyjnych stron oraz inteligentny podział na mniejsze fragmenty (chunks). Należy zadbać o to, aby w każdym fragmencie znalazła się meta-informacja o nazwie linii lotniczej (tzw. Metadata Tagging), co uchroni model przed pomyleniem bagażu LOT z Ryanairem.

Vector Database: Baza do przechowywania wektorów (np. ChromaDB lub FAISS do wersji lokalnej/POC, Pinecone/Qdrant dla chmury) z wykorzystaniem modeli osadzeń od OpenAI (np. text-embedding-3-small).

C. Silnik AI i RAG (Backend) - Must have
System Prompt & Guardrails: Zaawansowany prompt systemowy narzucający rolę ("Jesteś asystentem pasażera...") oraz Guardrails, czyli zabezpieczenie uniemożliwiające chatbotowi:

Odpowiadanie na pytania niezwiązane z lotnictwem/regulaminami (np. polityka, programowanie).

Zmyślanie informacji (halucynacje). Jeśli system nie znajdzie odpowiedzi w RAG, musi odpowiedzieć: "Nie znalazłem takiej informacji w dostępnych regulaminach".

Generowanie odpowiedzi (OpenAI API): Wykorzystanie modelu (np. gpt-4o-mini – idealny do szybkich i tanich POC) do syntezy odpowiedzi na podstawie pobranego kontekstu.

D. Funkcje Zaawansowane (Optymalizacja) - Nice to have
Intent Classification: Prosty model LLM lub klasyfikator przed głównym RAG-iem, który ocenia, czy intencją użytkownika jest pytanie o regulamin, przywitanie ("Cześć"), czy też zadanie odrzucone przez Guardrails.

Query Rewriting: Zmiana zapytania w oparciu o historię czatu. Jeśli użytkownik zapyta "Ile kosztuje nadbagaż w Ryanair?", a następnie zada pytanie "A jak to wygląda w LOT?", system przepisze drugie zapytanie na "Ile kosztuje nadbagaż w LOT?" przed wyszukaniem w bazie wektorowej.

Reranking: Zastosowanie modelu Rerankera (np. Cohere Rerank lub cross-encoder) na wynikach z bazy wektorowej w celu ułożenia pobranych dokumentów od najbardziej do najmniej trafnego względem zapytania użytkownika, co znacznie zwiększa precyzję odpowiedzi.

Tool Calling / Function Calling: Możliwość wywoływania zewnętrznych narzędzi przez model. Przykładowo, "Kalkulator Opcji" – jeśli użytkownik poda wymiary walizki (np. 55x40x20 cm), model może użyć narzędzia (skryptu Python), aby upewnić się na 100%, czy wymiary mieszczą się w limitach danej linii, zamiast polegać tylko na analizie semantycznej.

2. Plan Wykonania (Roadmapa POC)
Projekt najlepiej podzielić na kilkudniowe lub tygodniowe iteracje (sprinty).

Faza 1: Pozyskiwanie danych i przygotowanie bazy
Scraping: Napisanie skryptów (np. z użyciem BeautifulSoup, Playwright lub LangChain DocumentLoaders) do pobrania regulaminów Ryanair, Wizz Air, LOT, Lufthansa, Enter Air i KLM.

Czyszczenie danych: Usunięcie stopki, menu, formatowanie tekstu do czystego Markdowna.

Chunking i Embeddings: Podział dokumentów na fragmenty z zachowaniem metadanych (airline_name, source_url, last_updated). Wektoryzacja przez OpenAI API i zapis do bazy wektorowej (np. ChromaDB).

Faza 2: Podstawowy RAG
Retriever: Zbudowanie mechanizmu wyszukiwania semantycznego. Połączenie promptu użytkownika z wyszukiwaniem w bazie wektorowej.

Generator (OpenAI): Napisanie głównego łańcucha (np. przy użyciu LangChain lub czystego klienta OpenAI), który wstrzykuje pobrane fragmenty do promptu i generuje odpowiedź.

Zarządzanie źródłami: Wyciąganie metadanych (URL) z pobranych dokumentów i dołączanie ich do wygenerowanej odpowiedzi.

Faza 3: Guardrails i Frontend
Guardrails: Wdrożenie instrukcji weryfikujących intencję. Dodanie testowych zapytań (np. "Podaj przepis na pizzę"), aby upewnić się, że model odmawia odpowiedzi.

Streamlit UI: Zbudowanie interfejsu webowego. Implementacja st.chat_message, pola wejściowego oraz mechanizmu zapamiętywania historii rozmowy (st.session_state).

Integracja: Połączenie interfejsu UI w Streamlit z backendem (skryptami RAG) oraz dodanie ładnego wyświetlania źródeł (Citations).

Faza 4: Optymalizacja "Nice to have"
Query Rewriting: Dodanie małego kroku LLM przed retrieverem, który analizuje historię rozmowy i modyfikuje zapytanie użytkownika.

Reranking: Wpięcie dodatkowego modelu poprawiającego trafność wyników wyszukiwania (tzw. "Top-K").

Testy jakościowe (Q&A): Ręczne przetestowanie aplikacji przez zadanie ok. 20-30 trudnych pytań brzegowych (np. "Lecę najpierw Ryanair a potem LOT. Jaką walizkę mogę zabrać żeby pasowała do obu?").