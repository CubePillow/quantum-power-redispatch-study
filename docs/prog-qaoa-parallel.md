# Prog-QAOA parallelisiert (Paper Abschn. 4.1)

Ordner: `examples/prog_qaoa_parallel/`. Der bisherige Ansatz in `examples/prog_qaoa/` bleibt erhalten; nur dessen Tiefenzählung wurde korrigiert (siehe Nebenbefund). Der neue Ordner nutzt ihn über Imports (Programme, Mixer, Simulator, Instanzen, TTS-Scan, Zählung).

## Ziel

In der Time to Solution (TTS) ist die Schaltkreistiefe der Engpass von Prog-QAOA, siehe `docs/prog-qaoa.md`, Abschnitt „TTS-Skalierung“.

Der parallele Phasenoperator prägt **dieselbe Diagonale** e^{−iγ f(z)/scale} auf wie der sequentielle. Zustand, P(opt) und optimierte Winkel bleiben deshalb gleich, nur die Tiefe L(p) ändert sich. Die TTS wurde deshalb nicht neu optimiert. Sie wurde aus dem bestehenden Scan mit neu gezählter Tiefe berechnet (`tts_parallel.py`).

## Umsetzung: drei Ideen aus dem Paper

Das Paper nennt in Abschnitt 4.1 drei Wege:
- eigene Flags pro Prüfung, damit Prüfungen parallel laufen,
- die Zielfunktion in unabhängige Programme f = f₁ + … + f_L zerlegen,
- „quasi-parallele“ Summation mit zusätzlichen Registern.

Umgesetzt in `parallel_circuits.py`:

1. **Addierer ohne Flag.**
   - **Bisher** (`circuits.weighted_sum`): Für jede Anlage a und jede Stufe i wird ein Flag [z_a = i] gesetzt (mehrfach gesteuertes X), dann folgt eine flag-gesteuerte Draper-Addition, dann wird das Flag zurückgesetzt. Alle Schritte sind hintereinander, weil sie dasselbe Flag-Qubit nutzen.
   - **Jetzt:** Die ganze Funktion g_a(z_a) = term[a][z_a] wird als Polynom in den b Registerbits geschrieben (Möbius-Transformation): g_a(x) = Σ_S α_S Π_{q∈S} x_q.
   - Im Fourier-Raum des Akkumulators ist „+ g_a(z_a)“ dann je Akkumulator-Bit i eine Phase 2π·g_a(x)·2^i/2^m, also ein mehrfach gesteuertes Phasengatter pro Monom.
   - Ergebnis: Es gibt kein Flag-Qubit mehr. Alle Gatter sind diagonal und vertauschen miteinander.
2. **Round-Robin-Reihenfolge.** In Runde r arbeitet Register a auf Akkumulator-Bit (a + r) mod m. Verschiedene Anlagen laufen so gleichzeitig.
3. **Zerlegung mit eigenen Akkumulatoren.** Die O- und D-Programme verschiedener Zeitschritte lesen disjunkte Daten-Qubits. Mit getrennten Akkumulatoren laufen sie gleichzeitig. Drei Modi:
   - `slice`: ein Akkumulator je Zeitschritt,
   - `program`: einer je O/D-Programm,
   - `shared`: ein gemeinsamer Akkumulator, also nur die Ideen 1 und 2.

Dazu kommt eine QFT ohne die abschließenden SWAPs. Die SWAPs heben sich zwischen QFT und inverser QFT ohnehin auf. Die Programme C, W, Rampe und Wertebereich sowie die Mixer sind unverändert übernommen.

## Schaltkreis-Zeichnungen

Erzeugt mit `draw_parallel.py` auf `small.json` (n = 2, k = 3, T = 2, 8 Daten-Qubits), Variante X, Gewichte 1:1:100:100 wie bei den sequentiellen Zeichnungen in `docs/prog-qaoa-schaltkreis.md`. Die Drähte sind je Zeitschritt geordnet: erst die Daten-Qubits z_t, dann der Akkumulator des Zeitschritts.

**Eine Schicht, ein Akkumulator je Zeitschritt (`slice`).** Jedes Programm ist ein Kasten. O und D von t = 0 arbeiten auf z_0 und acc0, die von t = 1 auf z_1 und acc1. Sie teilen keinen Draht und stehen deshalb in derselben Spalte, laufen also gleichzeitig. C, W, Rampe, Wertebereich und Mixer wirken auf alle Daten-Qubits und bleiben hintereinander.

![Parallele Schicht, slice](figures/prog_qaoa_parallel/p1_layer_slice.png)

**Zum Vergleich: ein gemeinsamer Akkumulator (`shared`).** Nur die Ideen 1 und 2. Alle O/D-Programme brauchen denselben Akkumulator und laufen nacheinander, wie in der sequentiellen Schicht (`docs/figures/prog_qaoa/01_layer_x.png`).

![Parallele Schicht, shared](figures/prog_qaoa_parallel/p2_layer_shared.png)

Tiefe einer X-Schicht auf dieser Instanz (`draw_parallel.py` gibt sie aus):

| Schaltung   | Hilfsqubits | CNOT  | Tiefe |
| ----------- | ----------: | ----: | ----: |
| sequentiell |           7 | 1 412 | 1 932 |
| `shared`    |           6 | 1 252 | 1 514 |
| `slice`     |          12 | 1 252 |   956 |
| `program`   |          18 | 1 252 |   926 |

**Addierer ohne Flag, im Fourier-Raum.** Die Addition +Σ für O(t = 0, ℓ = 0): Die erste Spalte addiert die Konstante (offset + Σ α_∅). Danach folgt je Register a, Monom S und Akkumulator-Bit i ein gesteuertes Phasengatter mit den Bits aus S als Steuerung. Monome mit einem Bit ergeben einfach gesteuerte, das Monom mit beiden Bits ergibt zweifach gesteuerte Phasen.

![Fourier-Addierer](figures/prog_qaoa_parallel/p3_fourier_add.png)

PennyLane zeichnet diese Gatter hintereinander, weil sich ihre Steuerlinien im Bild kreuzen. Tatsächlich teilen die Gatter von z_0,0 und z_0,1 in jeder Runde keinen Draht. Das Schema zeigt die Reihenfolge: In Runde r arbeitet Register a auf Bit (a + r) mod m. Eine Spalte läuft also gleichzeitig. Auf dem letzten Bit (acc0[0]) fallen bei dieser Instanz alle Phasen weg, weil die Winkel dort Vielfache von 2π sind.

![Round-Robin](figures/prog_qaoa_parallel/p3b_round_robin.png)

**Überlast O und Nachfrage D.** Gleicher Ablauf wie sequentiell, nur ohne Flag: QFT, +Σ im Fourier-Raum, inverse QFT, dann die Phase. Bei O ist das die Phase auf dem Vorzeichenbit (X, Rφ, X), bei D die Quadrat-Phase s² aus Ein- und Zwei-Qubit-Phasen. Danach wird alles zurückgerechnet. Der Akkumulator von D ist kürzer (3 statt 6 Bits) und nutzt die unteren Bits desselben Registers acc0.

![Überlast O](figures/prog_qaoa_parallel/p4_overload_O.png)

![Nachfrage D](figures/prog_qaoa_parallel/p5_demand_D.png)

## Nebenbefund: Tiefe ohne GlobalPhase-Barrieren

PennyLane-Zerlegungen gesteuerter Gatter erzeugen `qml.GlobalPhase`-Operationen ohne Qubits.
- `qml.specs` zählt jede davon als eine Schicht **auf allen Qubits**, also als Barriere. Beispiel: zwei unabhängige Hadamard-Paare haben Tiefe 2, mit einer GlobalPhase dazwischen Tiefe 5.
- Eine globale Phase hat physikalisch keine Wirkung.
- `resources.count` (beide Ordner nutzen dieselbe Funktion) entfernt sie deshalb und bestimmt die Tiefe als längste Kette von Gattern, die sich ein Qubit teilen.

**Folge für die bisherigen Ergebnisse:** Mit `qml.specs` waren die Tiefen um 8–29 % (X) bzw. 36–59 % (Grover) zu hoch. Inzwischen zählt auch `examples/prog_qaoa/resources.count` so, und der TTS-Scan wurde mit `tts_scan.py --recount` neu gezählt; P(opt) bleibt dabei gleich. Die Zahlen in `docs/prog-qaoa.md` und `docs/prog-qaoa-schaltkreis.md` sind entsprechend aktualisiert. Die Spalte `depth_old` in `tts_parallel.jsonl` enthält noch die alten `qml.specs`-Werte.

## Ergebnis

Gleiche 50 Instanzen wie im TTS-Scan (5 Familien × 10 SimBench-Seeds), Gewichte 1:0:100:100. Alle Werte sind Mediane über die Seeds; „Anc.“ ist die Zahl der Hilfsqubits.

![Sequentiell vs. parallel](figures/prog_qaoa/16_tts_parallel.png)

| Familie  | Variante | L(1) sequentiell | L(1) slice | L(1) program | Anc. seq / slice / program | TTS* seq | TTS* slice | Gewinn |
| -------- | -------- | ---------------: | ---------: | -----------: | -------------------------: | -------: | ---------: | -----: |
| n2_k3_T2 | X        |            2 706 |      1 433 |        1 346 |               12 / 22 / 28 |  6.6·10⁵ |    3.3·10⁵ |  2.0× |
|          | Grover   |            4 482 |      3 194 |        3 107 |               12 / 22 / 38 |  4.1·10⁵ |    2.9·10⁵ |  1.4× |
| n3_k3_T2 | X        |            3 345 |      1 359 |        1 245 |               11 / 20 / 40 |  5.3·10⁶ |    2.1·10⁶ |  2.5× |
|          | Grover   |            6 849 |      4 850 |        4 736 |               11 / 20 / 40 |  4.5·10⁶ |    3.2·10⁶ |  1.4× |
| n2_k3_T3 | X        |            3 039 |      1 154 |        1 123 |               12 / 33 / 42 |  7.6·10⁶ |    2.9·10⁶ |  2.6× |
|          | Grover   |            7 652 |      5 819 |        5 788 |               12 / 30 / 39 |  3.7·10⁶ |    2.7·10⁶ |  1.4× |
| n2_k5_T2 | X        |           12 774 |      6 504 |        6 407 |               12 / 22 / 37 |  1.9·10⁷ |    1.0·10⁷ |  1.9× |
|          | Grover   |           28 889 |     22 585 |       22 488 |               12 / 22 / 37 |  1.3·10⁷ |    9.8·10⁶ |  1.3× |
| n2_k3_T4 | X        |            4 297 |      1 201 |        1 155 |               12 / 41 / 53 |  8.7·10⁷ |    2.4·10⁷ |  3.7× |
|          | Grover   |           12 759 |     10 231 |       10 183 |               12 / 41 / 59 |  4.9·10⁷ |    3.9·10⁷ |  1.3× |

„Gewinn“ = TTS* sequentiell / TTS* slice. Im Modus `program` ist der Gewinn kaum größer (1,9–3,8× bei X).

Auf `small.json` (`parallel_resources.py --blocks`) sieht man, woher der Gewinn kommt:

| Block            | Gatter seq. | Tiefe seq. | Gatter parallel | Tiefe parallel |
| ---------------- | ----------: | ---------: | --------------: | -------------: |
| O je (t, ℓ)      |         887 |        485 |             939 |            368 |
| D je t           |         500 |        303 |             446 |            208 |
| Schicht X        |       3 142 |      1 661 |           3 140 |            667 |
| Schicht Grover   |       6 061 |      3 004 |           6 059 |          2 011 |

- Pro Programm wird die Tiefe um ein Viertel bis ein Drittel kleiner, bei fast gleicher Gatterzahl und weniger CNOTs (1 012 statt 1 172 je X-Schicht).
- Der größte Teil des Gewinns kommt daher, dass die Zeitschritte gleichzeitig laufen.

**Bewertung.**

- **X profitiert stark:** 2- bis 3,7-mal kleinere TTS*. Der Gewinn wächst mit T, weil mehr Zeitschritte parallel laufen.
- **Grover nur 1,3- bis 1,4-mal:** Dort dominieren der Grover-Mixer und U_feas (zweimal je Schicht). Die werden hier nicht verändert.
- **Preis:** mehr Hilfsqubits, z. B. 41 statt 12 bei n2_k3_T4 (`slice`). Der Modus `program` braucht noch mehr Qubits für kaum weiteren Gewinn. `slice` ist der sinnvolle Kompromiss.
- **Zufallsziehen bleibt schneller.** Der Abstand schrumpft aber deutlich: bei X und n2_k3_T4 von etwa 290× auf 80× hinter Zufall |+⟩, bei Grover auf 2–5× hinter Zufall über U_feas.
- **Nächster Hebel für Grover:** Das Paper schlägt einen Grover-Mixer je Register bzw. Generator vor, parallel ausgeführt (Abschnitt 3, Max-K-Cut). Das ist allerdings ein anderer Mixer: P(opt) müsste neu optimiert werden.
- **Annahmen:** Die Tiefe gilt für All-to-all-Konnektivität, ohne SWAP-Routing und ohne Rauschen.

## Tests

`pytest examples/prog_qaoa_parallel -q`, 13 Tests:

1. Die Möbius-Koeffizienten reproduzieren jede Lookup-Tabelle.
2. `compute_sum` schreibt für jeden Registerwert, auch ungültige, genau offset + Σ term[a][z_a] mod 2^m in den Akkumulator. Geprüft in einer Simulation mit Überlagerung aller Werte (`small`, `simbench_seed7_T2`).
3. Jeder parallele Programm-Block (alle drei Akkumulator-Modi, beide Varianten) prägt exakt e^{−iγ·Wert/scale} auf und setzt seinen Akkumulator auf |0⟩ zurück. Das ist dieselbe Prüfung wie für die sequentielle Version.
4. Die Akkumulator-Layouts sind richtig, und es gibt kein Flag-Qubit.
5. Die parallele Schicht ist flacher als die sequentielle.
6. `count_gates` ignoriert GlobalPhase.

## Ausführen

Aus `examples/prog_qaoa_parallel/`:

```bash
python parallel_resources.py ../legacy/instances/small.json --blocks   # Gatter/Tiefe je Block und Schicht, alle Modi
python tts_parallel.py --jobs 12      # Tiefe neu zählen für alle Instanzen aus docs/results/prog_qaoa/tts_scan.jsonl
python plot_parallel.py               # -> docs/figures/prog_qaoa/16_tts_parallel.png
python draw_parallel.py ../legacy/instances/small.json   # Zeichnungen -> docs/figures/prog_qaoa_parallel/
python -m pytest -q                   # ca. 20 s
```

Daten: `docs/results/prog_qaoa_parallel/tts_parallel.jsonl`. Eine Zeile je (Instanz, Variante, p) mit `depth_old` (qml.specs), `depth_sequential`, `depth_slice`, `depth_program` und der TTS dazu.
