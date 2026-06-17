Na podstawie poniższego opisu zdefiniuj konkretne funkcjonalności oraz plan wykonania wskazanego czatu:

Airline Chatbot — asystent pasażera linii lotniczych oparty o RAG

1. Opis projektu



Airline Chatbot to POC, której celem jest ułatwienie pasażerom wyszukiwania informacji w regulaminach i stronach pomocy popularnych linii lotniczych działających na polskim rynku.

Aplikacja pozwala użytkownikowi zadawać pytania dotyczące np. bagażu podręcznego i rejestrowanego, czy też zwrotów biletów.



Projekt obsługuje 6 linii lotniczych:

1. Ryanair

2. Wizz Air

3. LOT

4. Lufthansa

5. Enter Air 

6. KLM Royal Dutch Airlines



2. Problem biznesowy i praktyczny use case



Regulaminy linii lotniczych są rozproszone, długie i pisane językiem formalnym. Pasażer, który chce szybko znaleźć odpowiedź, musi często przeszukiwać kilka stron przewoźnika, dokumenty PDF, formularze reklamacyjne albo sekcje FAQ.



Przykładowe problemy użytkownika:

„Czy w Ryanair mogę zabrać plecak i walizkę kabinową?”

„Czy Wizz Air zwróci pieniądze za odwołany lot?”

„Czym różni się bagaż podręczny w LOT i Ryanair?”



Aplikacja ma nie tylko wygenerować odpowiedź, ale również wskazać, na podstawie jakiego źródła została ona przygotowana.



3. Główna idea techniczna

Must have:

- RAG 

- guardrails

- scrapowanie danych do RAGa

- cytowanie źródeł

Nice to have:

- Klasyfikacja intencji

- Query rewriting

- reranking

- tool calling 



Uwaga: na frontend ma zostać wykorzystany streamlit, a AI providerem będzie OpenAI