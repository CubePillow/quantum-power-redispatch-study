# Der Prog-QAOA-Schaltkreis, Block für Block

Dieses Dokument erklärt den Schaltkreis aus [prog-qaoa.md](prog-qaoa.md) an der konkreten Instanz `examples/legacy/instances/small.json`. Alle Bitmuster und Registerinhalte in den Tabellen stammen aus `draw_circuits.py --trace`, das sie klassisch ausrechnet und mit einer Statevector-Simulation des echten Schaltkreises abgleicht. Alle Diagramme stammen aus `draw_circuits.py` (`docs/figures/prog_qaoa/`).

**Die Instanz.** Zwei Generatoren A (a=0) und B (a=1), je drei Stufen 0 / 10 / 20 MW, zwei Zeitschritte, eine Leitung:

| Größe | Wert |
|---|---|
| Kosten c_a | A: 1, B: 3 pro MW |
| Nachfrage τ_t | 20 MW, 30 MW |
| Leitungsfluss L_t | 1.0 · p_A + 0.2 · p_B |
| Grenze M_t | 19 MW (beide Zeitschritte) |
| Gewichte (Diagramme) | (μ_C, μ_W, μ_O, λ_D) = (1, 1, 100, 100) |

---

## 1 Überblick und Wires

![Überblick](figures/prog_qaoa/00_overview.svg)

Eine QAOA-Schicht besteht aus dem Phasenoperator (alle Programme nacheinander) und dem Mixer. Vor der ersten Schicht steht einmal der Anfangszustand U₀.

| Wires | Anzahl | Bedeutung |
|---|---|---|
| `z_t,a[1]`, `z_t,a[0]` | 4 Register × 2 = **8** | Integer-Register z_{t,a} ∈ {0,1,2} (b = ⌈log₂ 3⌉ = 2). `[1]` ist das höherwertige Bit: Wert 2 = `10`, Wert 1 = `01`. Wert 3 = `11` ist ungültig. |
| `acc[5]` … `acc[0]` | **6** | Akkumulator in Zweierkomplement. `acc[5]` ist das Vorzeichenbit (Wert −32), die übrigen zählen 16, 8, 4, 2, 1. |
| `flag` | **1** | Hilfs-Qubit „Register hat Wert i“, steuert die Additionen. |

Zusammen 15 Qubits. Das One-Hot-QUBO braucht 12 Daten-Qubits, Prog-QAOA nur 8 Daten-Qubits plus 7 Ancillas. Die Ancillas starten in |0⟩ und sind nach **jedem** Programm wieder |0⟩.

![Eine Schicht, Variante X](figures/prog_qaoa/01_layer_x.png)

Jeder Kasten ist ein Programm (`Block`). C, W, Rampe und Wertebereich berühren nur Daten-Qubits. O und D brauchen die Daten-Qubits **eines** Zeitschritts plus Akkumulator und Flag. Die Grover-Variante (`02_layer_grover.png`) hat statt `H` den Kasten `U_feas` und statt Rampe/Wertebereich/X-Mixer den Grover-Mixer.

**Warum die Phase so aussieht.** QAOA braucht pro Schicht e^{−iγ f(z)} auf jedem Basiszustand |z⟩. Ein Programm, das f in Teile f = f₁ + f₂ + … zerlegt, kann jeden Teil einzeln als Phase anwenden, denn diagonale Operatoren kommutieren und e^{−iγ(f₁+f₂)} = e^{−iγf₁} e^{−iγf₂}. Alle Winkel unten werden zusätzlich durch `scale` geteilt (Normierung, siehe prog-qaoa.md). Das Vorzeichen ist so gewählt, dass `PhaseShift(φ)` den Faktor e^{iφ} auf |1⟩ legt, also φ = −γ·Wert/scale.

---

## 2 Anfangszustand

### Variante X

Ein Hadamard auf jedem der 8 Daten-Qubits ergibt die Gleichverteilung über alle 2⁸ = 256 Bitmuster. Das sind 4⁴ Registerkombinationen, darunter auch der ungültige Wert 3 und alle Rampenverletzungen. Diese werden erst über die Strafprogramme (Abschnitt 6) unattraktiv gemacht.

### Variante Grover: nur zulässige Fahrpläne

Pro Generator ist ein Fahrplan ein Pfad (z₀, z₁) mit |z₁ − z₀| ≤ 1. Bei k = 3 sind das 7 Pfade, für zwei Generatoren also 7 · 7 = **49** Fahrpläne. Damit jeder dieselbe Amplitude 1/7 bekommt, zählt man, wie viele zulässige Fortsetzungen jeder Wert hat (`trace.md`):

| t | N_t(0) | N_t(1) | N_t(2) |
|---|---|---|---|
| 0 | 2 | 3 | 2 |
| 1 | 1 | 1 | 1 |

- **Register t=0**: Amplituden ∝ √N₀(i) = √2, √3, √2, normiert 0.5345, 0.6547, 0.5345. Präpariert mit `MottonenStatePreparation` auf 2 Qubits.
- **Register t=1**, gesteuert auf den Wert i von Register t=0 (offener Kreis = Steuerbit 0, voller Kreis = 1):
  - i = 0 → Werte {0, 1} mit je 0.7071
  - i = 1 → Werte {0, 1, 2} mit je 0.5774
  - i = 2 → Werte {1, 2} mit je 0.7071

Probe: 0.5345 · 0.7071 = 0.6547 · 0.5774 = 0.378 = 1/√7. Jeder zulässige Pfad hat die gleiche Amplitude, und unzulässige Pfade haben Amplitude 0.

![Anfangszustand Grover](figures/prog_qaoa/13_grover_init.png)

Oben sieht man das Muster je Generator: ein unkontrollierter Präparator, dann drei kontrollierte (Steuermuster `00`, `01`, `10` für die Werte 0, 1, 2). Bei T Zeitschritten wiederholt sich der kontrollierte Teil T−1 mal. Die Kosten wachsen also linear in T.

---

## 3 Kosten C und Schaltkosten W: Lookup-Phasen

C hängt pro Register nur von dessen Wert ab: c_a · p_{a,i}. Das Programm „wenn z = i, dann yield c_a p_{a,i}“ wird ein **mehrfach gesteuertes PhaseShift**, das genau auf dem Bitmuster von i feuert:

| Register | Wert 0 (`00`) | Wert 1 (`01`) | Wert 2 (`10`) |
|---|---|---|---|
| A (c=1) | 0 → kein Gatter | Phase −γ·10 | Phase −γ·20 |
| B (c=3) | 0 → kein Gatter | Phase −γ·30 | Phase −γ·60 |

Pro Wert gibt es ein Gatter: Das Ziel-Qubit ist `z[0]`, gesteuert durch `z[1]`. Ist das Bit des Ziels 0, wird es mit X umklammert. Werte ohne Kosten erzeugen kein Gatter. Bei 4 Registern sind das 8 gesteuerte Phasen bzw. 16 CNOTs nach Zerlegung.

![Kosten C](figures/prog_qaoa/04_cost_C.png)

W funktioniert genauso, nur auf zwei Registern (z_{0,a}, z_{1,a}) zugleich, also 4 Steuer-Qubits. Gefeuert wird auf dem Paar (i, j) mit dem Wert sf·|p_j − p_i|. In der Grover-Variante reichen die Nachbarpaare (0,1), (1,0), (1,2), (2,1), weil andere Paare nie Amplitude haben (`05_switch_W.png`, 4 Phasen je Generator). Variante X braucht alle Paare i ≠ j, also auch (0,2) und (2,0) (`05b_switch_W_x.png`, 6 Phasen je Generator).

---

## 4 Überlast O: rechnen, Vorzeichen prüfen, zurückrechnen

O lässt sich nicht als Lookup pro Register schreiben, weil die Überlast von der **Summe** über alle Generatoren abhängt. Deshalb rechnet das Programm L − M in den Akkumulator.

### Die Gatterfolge

![Überlast-Programm](figures/prog_qaoa/07_overload_O_t0_l0.png)

1. `QFT` auf acc: Der Akkumulator wechselt in die Fourier-Basis. Dort ist „addiere Konstante c“ nur eine Reihe von Phasen (`PhaseAdder`, Draper-Addierer) und braucht keine Übertrags-Ancillas.
2. `PhaseAdder(−19)`: der Startwert −M (unkontrolliert).
3. Pro Generator und Wert i mit Beitrag ≠ 0:
   - `MultiControlledX` setzt flag = 1 genau dann, wenn das Register den Wert i hat (rosa offene/volle Kreise = Bitmuster von i).
   - `PhaseAdder(S·p_i)`, gesteuert nur durch flag.
   - Dasselbe `MultiControlledX` setzt flag zurück auf 0.

   Der Umweg über flag spart Steuerungen: Die teure Addition hängt an einem Qubit statt an b.
4. `QFT†`: acc enthält jetzt L − M als Zweierkomplement-Zahl.
5. `X · Rφ · X` auf `acc[5]`: Phase −γ·μ_O genau dann, wenn das Vorzeichenbit 0 ist, also L ≥ M.
6. Rechte Hälfte: dieselben Gatter in umgekehrter Reihenfolge, Additionen werden zu Subtraktionen. acc und flag sind danach wieder exakt |0⟩.

### Durchgerechnet für z = (A=2, B=1 | A=1, B=2)

Zeitschritt 0: A = 20 MW, B = 10 MW, also L = 20 + 0.2 · 10 = 22 ≥ 19 → Überlast.

| Schritt | addiert | acc | Bits (Vorzeichen zuerst) | Wert |
|---|---|---|---|---|
| Start: −M | −19 | −19 | `101101` | −19 |
| flag ← [z_A = 2]; + S·p = 1.0·20 | 20 | 1 | `000001` | 1 |
| flag ← [z_B = 1]; + S·p = 0.2·10 | 2 | 3 | `000011` | 3 |

Vorzeichenbit 0 → acc ≥ 0 → **Phase e^{−iγ μ_O}**. Die Statevector-Prüfung findet genau `000011` im Akkumulator und flag = 0.

Zeitschritt 1: A = 10 MW, B = 20 MW, also L = 14 < 19.

| Schritt | addiert | acc | Bits | Wert |
|---|---|---|---|---|
| Start: −M | −19 | −19 | `101101` | −19 |
| + 1.0·10 | 10 | −9 | `110111` | −9 |
| + 0.2·20 | 4 | −5 | `111011` | −5 |

Vorzeichenbit 1 → **keine Phase**.

**Warum zurückrechnen?** Ohne Schritt 6 bliebe acc mit den Daten-Qubits verschränkt: Zu jedem Fahrplan gehörte ein anderer acc-Inhalt. Messen oder Ignorieren des Akkumulators würde die Superposition über die Fahrpläne zerstören, und der Mixer könnte keine Interferenz mehr erzeugen. Erst durch das Uncompute ist der Gesamteffekt eine reine Phase e^{−iγ μ_O [L≥M]} auf |z⟩, genau wie es QAOA verlangt. Der Test `test_each_program_circuit` prüft das für jedes Programm.

**Warum exakt?** Hier sind alle Beiträge ganzzahlig (Δ = 1), m = 6 Bits reichen für den Bereich −19 … +5. Bei reellen SimBench-Werten wählt `choose_sum` Δ und m so, dass der Vorzeichentest auf allen 3² Konfigurationen einer Zeitscheibe richtig ist. Das QUBO von Lee et al. bildet die Stufenfunktion [L ≥ M] dagegen nur näherungsweise über quadratische Terme ab.

---

## 5 Nachfrage D: derselbe Akkumulator, quadratische Phase

D_t = (P_t − τ_t)² nutzt dieselbe Summen-Routine mit S = 1 und Ziel τ_t. In `small.json` sind alle Werte Vielfache von Δ = 10 MW, deshalb reichen 3 Bits (−4 … 3) in Einheiten von 10 MW.

Zeitschritt 0 (P = 30, τ = 20):

| Schritt | addiert (×10 MW) | acc | Bits | Wert |
|---|---|---|---|---|
| Start: −τ | −2 | −2 | `110` | −20 MW |
| + p_A = 20 | 2 | 0 | `000` | 0 |
| + p_B = 10 | 1 | 1 | `001` | 10 MW |

Phase e^{−iγ λ_D (acc·Δ)²} mit (1 · 10)² = 100 = (P − τ)², also exakt. Zeitschritt 1 (P = 30, τ = 30) endet bei `000`, Phase 0.

**Die Quadrat-Phase.** Mit den Bits b₂ (Vorzeichen), b₁, b₀ gilt acc = −4b₂ + 2b₁ + b₀. Wegen b² = b folgt

acc² = 16b₂ + 4b₁ + b₀ − 16 b₂b₁ − 8 b₂b₀ + 4 b₁b₀.

Daraus entstehen drei `PhaseShift` (einer pro Bit) und drei `ControlledPhaseShift` (einer pro Paar), alle mit Winkel −γλ_DΔ²/scale mal Koeffizient. Das ist exakt und braucht kein weiteres Register.

![Quadrat-Phase](figures/prog_qaoa/09_square_phase.png)

---

## 6 Rampe und Wertebereich (nur Variante X)

- **Rampe**: Unzulässig sind bei k = 3 die Paare (0, 2) und (2, 0). Pro Generator ergibt das zwei Lookup-Phasen −γA auf den 4 Qubits (z_{0,a}, z_{1,a}), Muster `0010` und `1000` (`10_ramp.png`).
- **Wertebereich**: Der Wert 3 (`11`) ist ungültig. Pro Register gibt es eine gesteuerte Phase −γA (`11_domain.png`).

A ist die Spannweite von f auf den zulässigen Fahrplänen (bei Gewichten (1, 0, 100, 100): 129 890). Damit ist jede Verletzung teurer als jeder Qualitätsunterschied zwischen zulässigen Fahrplänen. Die Strafe hält die Amplitude unzulässiger Zustände klein, aber nicht null: In den Läufen landen 5–8 % der Wahrscheinlichkeit dort (prog-qaoa.md, Ergebnisse).

---

## 7 Mixer

| X-Mixer | Grover-Mixer |
|---|---|
| ![X-Mixer](figures/prog_qaoa/12_x_mixer.png) | ![Grover-Mixer](figures/prog_qaoa/14_grover_mixer.png) |

- **X-Mixer**: RX(2β) auf jedem Daten-Qubit, also e^{−iβX} pro Qubit. Er kippt einzelne Bits und mischt damit auch in ungültige Werte und Rampenverletzungen.
- **Grover-Mixer**: e^{−iβ|ψ₀⟩⟨ψ₀|} mit |ψ₀⟩ = U|0⟩. Umsetzung:
  1. `U_feas†` bildet |ψ₀⟩ auf |0…0⟩ ab.
  2. X auf allen Qubits und die vielfach gesteuerte Phase legen e^{−iβ} genau auf |0…0⟩.
  3. X zurück, dann `U_feas`.

  Weil der Operator nur |ψ₀⟩ und das orthogonale Komplement unterschiedlich behandelt und |ψ₀⟩ im zulässigen Unterraum liegt, bleibt jeder zulässige Zustand zulässig. Die Phasenoperatoren sind diagonal und ändern die Zulässigkeit ohnehin nicht. Deshalb ist P(zulässig) = 1 in jeder Schicht (Test `test_grover_stays_feasible`).

---

## 8 Kosten in Zahlen

Zerlegt in CNOT + Ein-Qubit-Gatter, `small.json`, Gewichte (1, 0, 100, 100). Tiefe = längste Kette von Gattern auf gemeinsamen Qubits, `qml.GlobalPhase` ignoriert (`resources.count`):

| Block | CNOT | Tiefe | Kommentar |
|---|---:|---:|---|
| C | 16 | 12 | 8 Lookup-Phasen, je 2 CNOT |
| O je (t,ℓ) | 348 | 485 | 2 × (QFT, 4 gesteuerte Addierer, 8 MCX, QFT†) |
| D je t | 186 | 303 | kleiner Akkumulator (3 Bits) |
| Rampe / Wertebereich | 80 / 8 | 99 / 5 | MCX mit 3 bzw. 1 Steuerung |
| X-Mixer | 0 | 1 | |
| Grover-Mixer | 1056 | 1448 | U† + 7-fach gesteuerte Phase + U |
| **Schicht X / Grover** | **1172 / 2140** | 1661 / 3004 | 15 Qubits |
| QUBO-Baseline | 48 | 64 | 12 Qubits, 24 ZZ-Paare |

Bei dieser Instanzgröße dominieren die Arithmetik (QFT, gesteuerte Addierer) und beim Grover-Mixer die Zustandspräparation. Der One-Hot-QUBO-Schaltkreis ist bei 12 Qubits viel flacher, bildet aber O nur näherungsweise ab und braucht One-Hot- und Rampen-Strafterme. Prog-QAOA tauscht also Gatter gegen Exaktheit, weniger Daten-Qubits (log k statt k) und, in der Grover-Variante, die vollständige Vermeidung von Straftermen. Wie sich dieses Verhältnis mit n, k, T und der Zahl der Leitungen verschiebt, ist Gegenstand von Aufgabe 4.

## Selbst erzeugen

Aus `examples/prog_qaoa/`:

```bash
python draw_circuits.py ../legacy/instances/small.json --trace
python draw_circuits.py ../legacy/instances/small.json --trace --no-figures --state 2 0 2 1
```

Der erste Befehl schreibt alle Diagramme und `trace.md`. Der zweite verfolgt einen anderen Fahrplan (Reihenfolge (t, a): z_{0,A}, z_{0,B}, z_{1,A}, z_{1,B}).
