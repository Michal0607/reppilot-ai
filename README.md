# RepPilot AI — mockup na Hackology

RepPilot AI to lokalny mockup aplikacji AI dla przedstawiciela handlowego. Aplikacja analizuje historię sprzedaży, segmentuje klientów, tworzy ranking klientów do kontaktu, prognozuje sprzedaż na 7 dni, rekomenduje produkty i optymalizuje trasę wizyt.

## Co pokazuje demo

- Dashboard sprzedaży.
- Segmentacja klientów: RFM + KMeans.
- Ranking klientów do kontaktu na podstawie recency, trendu sprzedaży i wartości klienta.
- Rekomendacje produktów.
- Prognoza sprzedaży na 7 dni.
- Optymalizacja trasy z OR-Tools.
- AI Copilot: domyślnie odpowiedź deterministyczna, opcjonalnie lokalna Ollama.
- Zakładka „Źródła” z założeniami mockupu.

## Instalacja lokalna — Windows PowerShell

```powershell
git clone <LINK_DO_REPO>
cd reppilot-ai
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Po uruchomieniu Streamlit powinien otworzyć aplikację w przeglądarce. Jeżeli nie, wejdź ręcznie w adres pokazany w terminalu, zwykle `http://localhost:8501`.

## Uruchomienie bez GitHub

```powershell
cd ŚCIEŻKA_DO_FOLDERU_PROJEKTU
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Opcjonalnie: lokalna Ollama

Aplikacja działa bez Ollamy. Po zaznaczeniu checkboxa „Użyj lokalnej Ollamy” próbuje wywołać lokalny model `gemma3:1b`.

Przykład:

```powershell
ollama pull gemma3:1b
streamlit run app.py
```

Jeżeli Ollama nie działa, aplikacja przełącza się na odpowiedź deterministyczną.

## Dane

Domyślnie aplikacja generuje syntetyczny plik `data/demo_sales.csv`. To pozwala odpalić projekt bez żadnych zewnętrznych API i bez prywatnych danych.

W aplikacji można też wgrać własny CSV. Minimalne wymagane kolumny:

| Kolumna | Znaczenie | Przykład |
|---|---|---|
| `invoice_id` | Identyfikator faktury, paragonu albo transakcji. Kilka wierszy może mieć ten sam `invoice_id`, jeżeli jedna faktura zawiera kilka produktów. | `INV-2026-0001` |
| `date` | Data sprzedaży/transakcji. Aplikacja używa jej do analizy trendów, recency i prognozy sprzedaży. Najlepiej stosować format `YYYY-MM-DD`. | `2026-05-19` |
| `customer_id` | Unikalny identyfikator klienta. Pozwala grupować zakupy tego samego klienta niezależnie od jego nazwy. | `CUST-001` |
| `customer_name` | Nazwa klienta widoczna w tabelach i rekomendacjach. | `Sklep Alfa` |
| `customer_size` | Wielkość klienta, np. mały, średni albo duży. W mockupie pomaga opisywać potencjał klienta i segmentować odbiorców. | `small`, `medium`, `large` |
| `lat` | Szerokość geograficzna lokalizacji klienta. Używana do wyznaczania trasy przedstawiciela. | `51.2465` |
| `lon` | Długość geograficzna lokalizacji klienta. Używana razem z `lat` do obliczania dystansu i kolejności wizyt. | `22.5684` |
| `product_id` | Unikalny identyfikator produktu. Pozwala analizować sprzedaż konkretnego produktu nawet wtedy, gdy jego nazwa się zmieni. | `P-001` |
| `product_name` | Nazwa produktu widoczna w dashboardzie, rekomendacjach i tabelach sprzedaży. | `Kawa Premium 1kg` |
| `category` | Kategoria produktu. Ułatwia analizę sprzedaży grup produktowych. | `Napoje`, `Przekąski` |
| `quantity` | Liczba sprzedanych sztuk/opakowań w danej pozycji transakcji. | `12` |
| `unit_price` | Cena jednostkowa produktu. | `24.99` |
| `revenue` | Wartość sprzedaży dla danego wiersza. Najczęściej `quantity * unit_price`. | `299.88` |

Przykładowy minimalny CSV:

```csv
invoice_id,date,customer_id,customer_name,customer_size,lat,lon,product_id,product_name,category,quantity,unit_price,revenue
INV-2026-0001,2026-05-19,CUST-001,Sklep Alfa,medium,51.2465,22.5684,P-001,Kawa Premium 1kg,Napoje,12,24.99,299.88
INV-2026-0001,2026-05-19,CUST-001,Sklep Alfa,medium,51.2465,22.5684,P-002,Baton Proteinowy,Przekąski,20,5.49,109.80
```

## Źródła i technologie

- Streamlit — framework do aplikacji danych w Pythonie: https://docs.streamlit.io/
- scikit-learn — ML w Pythonie, m.in. KMeans i RandomForestRegressor: https://scikit-learn.org/
- Google OR-Tools — optymalizacja tras i problemy VRP/TSP: https://developers.google.com/optimization
- Ollama Python library — opcjonalne lokalne LLM: https://github.com/ollama/ollama-python
- UCI Online Retail Dataset — publiczny zbiór referencyjny do struktury danych sprzedażowych: https://archive.ics.uci.edu/dataset/352/online+retail

## Ograniczenia

To jest mockup, nie produkcyjny system rekomendacyjny. Dane są syntetyczne, a rekomendacje służą do pokazania sposobu działania rozwiązania AI/analityki.
