# Prog-QAOA für den Redispatch

Diese Notiz beschreibt, wie das Redispatch-Problem des One-Pagers (Aufgabe 2, gate-basierte QAOA ohne große Strafterme) mit **Prog-QAOA** gelöst wird: B. Bakó, A. Glos, Ö. Salehi, Z. Zimborás, _Prog-QAOA: Framework for resource-efficient quantum optimization through classical programs_, Quantum (2025), arXiv:2209.03386.

Die Idee von Prog-QAOA: Der Phasenoperator wird nicht Term für Term aus einem QUBO/Ising-Modell gebaut. Stattdessen schreibt man für Zielfunktion und Nebenbedingungen **klassische Programme**, kompiliert sie zu Schaltkreisen und nutzt dabei ein festes Muster: _Wert in ein Register rechnen → Z-Phase proportional zum Wert → zurückrechnen_. Das Paper gliedert das in vier Schritte. Die Abschnitte 1–4 folgen genau diesen Schritten.

Den Schaltkreis selbst, Block für Block mit einem durchgerechneten Beispiel, erklärt [prog-qaoa-schaltkreis.md](prog-qaoa-schaltkreis.md).

| Schritt (Paper, Abschn. 2)        | Datei                                                                   | Inhalt                                                                                           |
| --------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| 1 Problembeschreibung             | Abschnitt 1 dieses Dokuments (Text, kein Code)                          | Variablen, Zielfunktion, Nebenbedingungen                                                        |
| 2 Programmvorbereitung            | `examples/prog_qaoa/programs.py`                                        | Programme für C, W, O, D, Rampe, Wertebereich                                                    |
| 3 Schaltkreis-Implementierung     | `examples/prog_qaoa/circuits.py`                                        | Programme als PennyLane-Schaltkreise                                                             |
| 4 Mixer und Anfangszustand        | `examples/prog_qaoa/mixers.py`                                          | Variante X und Variante Grover                                                                   |
| Hilfsdatei (kein eigener Schritt) | `examples/prog_qaoa/encoding.py`                                        | Register-Layout (Binärkodierung), Basisindex ↔ Fahrplan, Zulässigkeitsprüfung, Laden der Instanz |
| Ausführen, Prüfen, Ressourcen     | `prog_qaoa.py`, `resources.py`, `test_prog_qaoa.py`, `draw_circuits.py` | QAOA-Lauf, Verifikation, Gatterzählung, Diagramme                                                |

![Eine Prog-QAOA-Schicht](figures/prog_qaoa/00_overview.svg)

---

## 1 Problembeschreibung

**Variablen.** Für jeden Zeitschritt t = 0, …, T−1 und Generator a = 0, …, n−1 wird ein Zustand z_{t,a} ∈ {0, …, k−1} gewählt. Prog-QAOA speichert jede Variable als **Integer-Register** mit b = ⌈log₂ k⌉ Qubits, nicht als One-Hot-Block mit k Qubits:

| Kodierung                 | Daten-Qubits | k=3, n=2, T=2 | k=5, n=3, T=2 |
| ------------------------- | ------------ | ------------- | ------------- |
| One-Hot-QUBO (Lee et al.) | n·k·T        | 12            | 30            |
| Prog-QAOA (binär)         | n·T·⌈log₂ k⌉ | 8             | 18            |

Register r = t·n + a, also dieselbe Reihenfolge (Zeit, Generator) wie die Zustands-Tupel von `RedispatchInstance`. Die Wires heißen `z_t,a[j]` (j = 0 ist das niederwertigste Bit); im Zustandsvektor ist der Basisindex big-endian über die Daten-Wires gelesen (PennyLane-Konvention, siehe `encoding.Layout`).

**Zielfunktion** (unverändert aus dem One-Pager, berechnet von `RedispatchInstance.evaluate`):

f(z) = μ_C·C(z) + μ_W·W(z) + μ_O·O(z) + λ_D·D(z)

- C = Σ_{t,a} c_a·p_{a,z_{t,a}} – Produktionskosten
- W = Σ_{t,a} sf·|p_{a,z_{t+1,a}} − p_{a,z_{t,a}}| – Schaltkosten
- O = Σ_{t,ℓ} [L_{t,ℓ}(z) ≥ M_{t,ℓ}] mit L_{t,ℓ} = Σ_a S_{ℓ,a}·p_{a,z_{t,a}} – Anzahl Überlastungen (Zielgröße, keine harte Nebenbedingung)
- D = Σ_t (P_t(z) − τ_t)² mit P_t = Σ_a p_{a,z_{t,a}} – weiche Nachfrage-Abweichung

**Nebenbedingungen.**

- Rampe (hart): |z_{t+1,a} − z_{t,a}| ≤ 1.
- Wertebereich: z_{t,a} < k. Nur nötig, wenn k keine Zweierpotenz ist, weil ein b-Bit-Register auch k, …, 2^b − 1 darstellen kann (bei k = 3 also den ungültigen Wert 3).
- Die One-Hot-Bedingung des QUBO entfällt: Ein Integer-Register hat immer genau einen Wert.

**Instanzen.** `encoding.load_instance` lädt wie `qubo_adapter.py` entweder eine JSON-Datei oder baut mit `RedispatchInstance.from_simbench` eine SimBench-Instanz (Lastfluss + `S.npy` → `reduce.py`). Referenzoptimum: Enumeration aller zulässigen Fahrpläne (`classical_solver.py`), zusätzlich MILP, wenn `gurobipy` installiert ist.

---

## 2 Programmvorbereitung

Für die Zielfunktion und jede Nebenbedingung gibt es ein klassisches Programm. Ein Nebenbedingungs-Programm liefert 0, wenn sie erfüllt ist, sonst einen positiven Wert. Die explizite pseudo-boolesche Form (QUBO/HOBO) wird nie gebraucht. Alle Programme stehen vektorisiert in `programs.py` und werden gegen `RedispatchInstance.evaluate` geprüft.

`yield v` bedeutet wie im Paper (Alg. 5): „wende eine Z-Phase proportional zu v an und rechne weiter“, ohne den Wert in einer Summe zu sammeln.

**Algorithmus 1 – Produktionskosten C** (exakt)

```
for t, a:
    for i in 0..k-1:
        if z[t,a] = i:  yield c_a · p[a,i]
```

**Algorithmus 2 – Schaltkosten W** (exakt)

```
for t in 0..T-2, a:
    for (i, j), i ≠ j:                        # Variante Grover: nur |i-j| = 1
        if z[t,a] = i and z[t+1,a] = j:  yield sf · |p[a,j] - p[a,i]|
```

In der Grover-Variante treten nur rampen-zulässige Paare auf, deshalb genügen die Nachbarpaare (wie im QUBO des Repos).

**Algorithmus 3 – gewichtete Festkomma-Summe** (Unterprogramm für O und D)

```
acc ← round(-target / Δ)                      # m-Bit-Zweierkomplement
for a in 0..n-1:
    flag ← [z[t,a] = i]  für das i, das z[t,a] hält
    if flag:  acc ← acc + round(w_a · p[a,i] / Δ)   (mod 2^m)
    uncompute flag
```

**Algorithmus 4 – Überlast O** (exakt nach Wahl von Δ)

```
for t, ℓ:
    acc ← Alg. 3 mit w = S[ℓ,·], target = M[ℓ,t]        # acc ≈ (L - M)/Δ
    yield [acc ≥ 0]                                    # Vorzeichenbit = 0
    uncompute acc
```

**Algorithmus 5 – Nachfrage D**

```
for t:
    acc ← Alg. 3 mit w = 1, target = τ_t               # acc ≈ (P - τ)/Δ
    yield (acc · Δ)²
    uncompute acc
```

**Algorithmus 6 – Rampe** (Strafprogramm, nur Variante X)

```
for t in 0..T-2, a:
    for i, j < k with |i - j| > 1:
        if z[t,a] = i and z[t+1,a] = j:  yield A
```

**Algorithmus 7 – Wertebereich** (Strafprogramm, nur Variante X, nur falls k ≠ 2^b)

```
for t, a:
    for i in k..2^b - 1:
        if z[t,a] = i:  yield A
```

### Festkomma-Auflösung (`choose_sum`)

O und D sind die einzigen Stellen, an denen reelle Zahlen in ein Register müssen. `choose_sum` wählt die Auflösung Δ und die Registerbreite m:

1. **Exaktes Gitter**: Sind alle Werte ganzzahlige Vielfache eines gemeinsamen Δ (ggT, z. B. 10 MW-Schritte in `small.json`), wird Δ = ggT verwendet. Dann ist die Rechnung exakt.
2. **Sonst** wird m erhöht, bis das Kriterium auf **allen** k^n Konfigurationen einer Zeitscheibe erfüllt ist. Das ist billig, weil O und D nur von z_t abhängen:
   - O: Der quantisierte Vorzeichentest muss überall gleich `L ≥ M` sein. **O ist damit exakt**, auch bei reellen SimBench-Daten.
   - D: Der Fehler von (P−τ)² darf höchstens `--d-tol` (Standard 10⁻³) mal dem größten Wert sein.

Ungültige Registerwerte addieren 0. Die Registerbreite deckt auch diese Fälle ab, es gibt also keinen Überlauf.

| Instanz                             | O                                                                   | D                                                                |
| ----------------------------------- | ------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `small.json`                        | Δ = 1, m = 6, exaktes Gitter                                        | Δ = 10 MW, m = 3, exakt                                          |
| `three_steps.json`                  | Δ = 1, m = 5, exakt                                                 | Δ = 5 MW, m = 3–4, exakt                                         |
| SimBench seed 1 (n=2, k=3, T=2)     | gerundet, m = 3–6, Vorzeichentest auf allen Konfigurationen geprüft | Δ = 2 MW, m = 11, exakt                                          |
| `simbench_seed7_T2.json` (n=3, k=5) | gerundet, m = 3–7, geprüft                                          | gerundet, m = 12, max. Fehler ≈ 1.6·10³ MW² bei Werten bis ≈ 10⁶ |

**Vergleich mit dem QUBO.** Das QUBO von Lee et al. kann die Indikatorfunktion [L ≥ M] nur über Hilfsterme annähern (`Q_O`). Das Programm rechnet O exakt. Auf allen geprüften Instanzen ist der maximale Fehler der Programme gegenüber `evaluate` für C, W und O gleich 0.

### Penalty A und Normierung

- Variante X: A = `--penalty` × (Spannweite von f auf den zulässigen Fahrplänen). Damit ist jede einzelne Verletzung teurer als jeder Unterschied zwischen zulässigen Fahrplänen. Variante Grover braucht kein A.
- Die Phase wird durch `scale` geteilt (Standardabweichung der Phasenwerte auf dem Träger des Anfangszustands), damit γ-Bereiche zwischen Instanzen vergleichbar sind. Konstante Verschiebungen sind eine globale Phase.

---

## 3 Schaltkreis-Implementierung

Jedes Programm wird zu einem Teilschaltkreis (`circuits.py`, PennyLane). Ancillas: **ein Akkumulator** `acc` (m Bits, Zweierkomplement, Vorzeichenbit zuerst) und **ein Flag-Qubit**. Beide werden von allen O- und D-Programmen nacheinander benutzt und danach jeweils wieder auf |0⟩ gesetzt.

| Baustein                  | PennyLane                                                                | Zweck                                                                                                     | Paper                        |
| ------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------- | ---------------------------- |
| `mc_phase(φ, wires, i)`   | `qml.ctrl(qml.PhaseShift)` mit offenen/geschlossenen Steuerungen         | `yield` eines Lookup-Werts: Phase e^{iφ} genau auf \|i⟩                                                   | Alg. 5                       |
| `eq_flag(wires, i, flag)` | `qml.MultiControlledX(control_values=bits(i))`                           | flag ⊕= [Register = i]                                                                                    | App. C.1                     |
| `weighted_sum`            | `qml.QFT`, `qml.PhaseAdder`, `qml.ctrl(…, flag)`, `qml.adjoint(qml.QFT)` | Alg. 3: Konstanten werden im Fourier-Raum als Phasen addiert, je Addition nur ein Steuer-Qubit (das Flag) | Abschn. 3.1, App. C          |
| `unweighted_sum`          | dieselben Gatter rückwärts, Subtraktion statt Addition                   | Uncompute von Alg. 3                                                                                      | Abschn. 2                    |
| `sign_phase(φ, acc)`      | `X · PhaseShift · X` auf dem Vorzeichenbit                               | Phase, falls acc ≥ 0                                                                                      | –                            |
| `square_phase(θ, acc)`    | `PhaseShift`, `ControlledPhaseShift`                                     | e^{−iθ·acc²}, exakt mit O(m²) Gattern                                                                     | Abschn. 2 („sum ↦ (sum−1)²“) |

`square_phase` nutzt, dass acc = Σ_j c_j b_j mit c_{m−1} = −2^{m−1} (Zweierkomplement) und b_j² = b_j gilt:

acc² = Σ_j c_j² b_j + 2 Σ_{j<l} c_j c_l b_j b_l.

Das ergibt eine Phase pro Bit und eine kontrollierte Phase pro Bit-Paar.

Jedes Programm ist ein `Block` (eigene `Operation`). In Diagrammen erscheint es als ein Kasten, für Simulation und Zählung zerfällt es in die Gatter oben. Der Phasenoperator ist

U_P(γ) = Π_Programme exp(−iγ·Gewicht·Wert/scale)

mit allen Ancillas am Ende wieder in |0⟩. Er wirkt also auf dem Datenregister wie diag(e^{−iγ f(z)/scale}). Das ist genau die Eigenschaft, die Prog-QAOA braucht, und sie wird getestet (siehe Verifikation).

| Phasenoperator, Variante X                     | Überlast-Programm O (t=0, ℓ=0)                           |
| ---------------------------------------------- | -------------------------------------------------------- |
| ![Schicht X](figures/prog_qaoa/01_layer_x.png) | ![O-Programm](figures/prog_qaoa/07_overload_O_t0_l0.png) |

Weitere Diagramme in `docs/figures/prog_qaoa/`: `03_eq_flag`, `04_cost_C`, `05_switch_W` (Variante Grover, nur Nachbarpaare), `05b_switch_W_x` (Variante X, alle Paare i ≠ j), `06_weighted_sum_O_t0_l0`, `08_demand_D_t0`, `09_square_phase`, `10_ramp`, `11_domain`.

---

## 4 Mixer und Anfangszustand

Das Paper erlaubt, Nebenbedingungen statt über Programme über Anfangszustand und Mixer abzudecken („reduce the set of constraints“). Beide Wege sind implementiert (`--variant x|grover|both`).

### Variante X – Nebenbedingungen als Programme

- Anfangszustand |+⟩^{⊗N} auf den Daten-Qubits (alle 2^{nTb} Registerwerte, auch ungültige).
- Mixer e^{−iβ Σ_q X_q} = RX(2β) auf jedem Daten-Qubit.
- Rampe und Wertebereich als Strafprogramme (Alg. 6, 7) im Phasenoperator.

### Variante Grover – Nebenbedingungen im Mixer

- U bereitet die **Gleichverteilung über alle rampen-zulässigen Fahrpläne** vor. Generatoren sind unabhängig, also U = ⊗_a U_a.
- U_a nutzt **Pfadzählung**. N_t(i) ist die Zahl zulässiger Fortsetzungen ab Zeit t mit z_t = i:
  N_{T−1}(i) = 1, N_t(i) = Σ_{|j−i|≤1, 0≤j<k} N_{t+1}(j).
  Register t = 0 erhält Amplituden ∝ √N_0(i) (`qml.MottonenStatePreparation`). Register t > 0 erhält, gesteuert auf z_{t−1} = i, Amplituden ∝ √N_t(j) für |j − i| ≤ 1 (`qml.ctrl(MottonenStatePreparation)`). Jeder zulässige Pfad hat dann die Amplitude 1/√(Σ_i N_0(i)).
- Grover-Mixer (Bärtschi & Eidenbenz): e^{−iβ|ψ₀⟩⟨ψ₀|} = U · (Phase e^{−iβ} auf |0…0⟩) · U†.
- Der Zustand verlässt nie den zulässigen Unterraum, deshalb entfallen Rampen- und Wertebereichs-Programme.

| Anfangszustand U (Variante Grover)              | Grover-Mixer                                           |
| ----------------------------------------------- | ------------------------------------------------------ |
| ![U_feas](figures/prog_qaoa/13_grover_init.png) | ![Grover-Mixer](figures/prog_qaoa/14_grover_mixer.png) |

**Kosten des zulässigen Anfangszustands** (One-Pager, Aufgabe 2): pro Generator ein Mottonen-Präparator auf b Qubits plus (T−1)·k kontrollierte Präparatoren mit b Steuer-Qubits. Der Aufwand ist also O(n·T·k·poly(b)), linear in T, weil die Rampe nur benachbarte Zeitschritte koppelt. Der Grover-Mixer braucht U und U† in **jeder** Schicht. Das ist der teuerste Teil dieser Variante (siehe Ressourcen).

---

## Simulation und Verifikation

**Diagonal-äquivalente Simulation.** Weil jedes Programm seine Ancillas zurückrechnet, simuliert `prog_qaoa.Simulator` nur die 2^{nTb} Daten-Amplituden: Phase diag(e^{−iγf/scale}), dann RX auf allen Daten-Qubits bzw. das Rang-1-Update ψ ← ψ − (1−e^{−iβ})·ψ₀⟨ψ₀|ψ⟩. Optimierer: COBYLA, ein Linear-Ramp-Start plus Zufallsstarts (wie im Baseline-Branch).

**Verifikation** (`pytest examples/prog_qaoa -q`, 20 Tests):

1. Programme = `evaluate` auf allen zulässigen Fahrplänen (`small`, `three_steps`, `simbench_seed7_T2`, beide Varianten).
2. Jeder Programm-Block einzeln als voller Schaltkreis (`default.qubit`): Ancillas wieder |0⟩ (Norm < 10⁻⁹), Phasen = e^{−iγ·Wert/scale}.
3. `feasible_prep` erzeugt exakt die Gleichverteilung über die 49 zulässigen Fahrpläne von `small.json`.
4. Voller QAOA-Schaltkreis (Daten + Ancillas) = diagonal-äquivalenter Simulator für p = 2.
5. Grover-Variante: Wahrscheinlichkeit außerhalb des zulässigen Unterraums < 10⁻²⁰.
6. Festkomma-Vorzeichentest exakt auf zufälligen reellen Daten.
7. Time to Solution: Shot-Formel, Warmstart-Interpolation, Tiefenmodell L(p) gegen die exakte Tiefe des vollen Schaltkreises (Prog-QAOA und QUBO-Baseline).

`prog_qaoa.py --verify` wiederholt Punkt 4 mit den optimierten Parametern (|⟨Simulator|Schaltkreis⟩| = 1.000000000000, Ancilla-Norm ≈ 10⁻¹⁴).

---

## Ergebnisse

p = 3, 10 Starts, COBYLA 300 Iterationen, 1000 Shots. P(opt) ist die Wahrscheinlichkeit des exakten Optimums, Approx. = (f_max − E[f | zulässig])/(f_max − f_min) auf den zulässigen Fahrplänen.

| Instanz / Gewichte (C,W,O,D)                 | Optimum   | Variante | P(zulässig) | P(opt) | Approx. | Bester Shot |
| -------------------------------------------- | --------- | -------- | ----------- | ------ | ------- | ----------- |
| `small` Cost priority (1,0,0,100)            | 70        | X        | 0.951       | 0.030  | 0.855   | Rang 1/49   |
|                                              |           | Grover   | 1.000       | 0.071  | 0.929   | Rang 1/49   |
| `small` Overload priority (1,0,100,100)      | 110       | X        | 0.944       | 0.031  | 0.833   | Rang 1/49   |
|                                              |           | Grover   | 1.000       | 0.071  | 0.929   | Rang 1/49   |
| `small` Switching priority (1,10,100,100)    | 210       | X        | 0.949       | 0.041  | 0.856   | Rang 1/49   |
|                                              |           | Grover   | 1.000       | 0.071  | 0.929   | Rang 1/49   |
| SimBench seed 1, n=2, k=3, T=2 (1,0,100,100) | 2.809·10⁷ | X        | 0.925       | 0.054  | 0.753   | Rang 1/49   |
|                                              |           | Grover   | 1.000       | 0.076  | 0.972   | Rang 1/49   |

Beobachtungen:

- Die Grover-Variante ist **immer zulässig** und liefert ein besseres Approximationsverhältnis als X + Strafterme. Bei X gehen 5–8 % der Wahrscheinlichkeit auf unzulässige Zustände.
- Bei GM-QAOA hängt die Verteilung nur vom Energiespektrum ab: Zustände gleicher Energie haben dieselbe Amplitude. Deshalb sind die P(opt)-Werte auf `small` für verschiedene Gewichte fast gleich.
- Das exakte Optimum wird in allen Fällen unter 1000 Shots gefunden. Bei 49 zulässigen Fahrplänen ist das allerdings keine schwere Aufgabe.

### Ressourcen pro Schicht

Zerlegt in CNOT + Ein-Qubit-Gatter (`resources.count`). Mehrfach gesteuerte Gatter werden ohne zusätzliche Work-Wires zerlegt. Die Tiefe ist die längste Kette von Gattern, die sich ein Qubit teilen. `qml.GlobalPhase` wird dabei ignoriert: `qml.specs` zählt sie als Barriere über alle Qubits und hat die Tiefen früher um 8–59 % zu hoch angegeben (siehe `docs/prog-qaoa-parallel.md`, „Nebenbefund“). `small.json`, Overload priority:

| Block                                        | Qubits | Gatter | CNOT | Tiefe |
| -------------------------------------------- | -----: | -----: | ---: | ----: |
| C (Lookup-Phasen)                            |      8 |     56 |   16 |    12 |
| O, je (t,ℓ)                                  |     11 |    887 |  348 |   485 |
| D, je t                                      |     11 |    500 |  186 |   303 |
| Rampe (nur X)                                |      8 |    284 |   80 |    99 |
| Wertebereich (nur X)                         |      8 |     20 |    8 |     5 |
| X-Mixer                                      |      8 |      8 |    0 |     1 |
| Anfangszustand Grover (einmalig)             |      8 |   1146 |  356 |   434 |
| Grover-Mixer                                 |      8 |   3231 | 1056 |  1448 |
| **Schicht Prog-QAOA X**                      |     15 |   3142 | 1172 |  1661 |
| **Schicht Prog-QAOA Grover**                 |     15 |   6061 | 2140 |  3004 |
| **Schicht QUBO-Baseline** (One-Hot, X-Mixer) |     12 |    144 |   48 |    64 |

SimBench seed 1 (n=2, k=3, T=2): 8 Daten- + 12 Ancilla-Qubits (acc 11 Bits). Schicht X: 6668 Gatter / 2584 CNOT / Tiefe 2705. Schicht Grover: 9587 / 3552 / 4048. QUBO: 12 Qubits, 144 / 48 / 64. Die D-Blöcke sind hier mit 11 Akkumulator-Bits deutlich teurer (2224 Gatter, Tiefe 847 je t).

**Einordnung.** Auf diesen winzigen Instanzen ist die One-Hot-QUBO-Schicht deutlich billiger. Prog-QAOA spart Daten-Qubits, braucht aber m+1 Ancillas und arithmetische Gatter. Die Vorteile von Prog-QAOA sind hier andere:

1. **O wird exakt** statt über eine QUBO-Näherung abgebildet.
2. **Keine One-Hot-Strafterme**, und in der Grover-Variante gar keine Strafterme.
3. Daten-Qubits wachsen mit log k statt k.
4. Die Arithmetik skaliert polynomiell in n und L. Das QUBO für O braucht dagegen Hilfsvariablen bzw. Approximationen.

Ob der Gatter-Overhead bei größeren Instanzen kippt, ist offen und gehört zu Aufgabe 4 (Skalierung).

### Vergleich mit QUBO-QAOA (Baseline)

Referenz ist das Standard-QAOA aus Branch `baseline-standard-x-mixer` (`qaoa_baseline.py`, Commit 77bc940). Es verwendet die One-Hot-Kodierung mit `build_qubo` und X-Mixer und setzt One-Hot und Rampe nur über Strafterme durch. Es nutzt denselben Optimierer (COBYLA, Linear-Ramp- plus Zufallsstarts) und dieselbe Definition von P(opt) und Approx. Das Strafgewicht ρ skaliert λ_hard (siehe Baseline-README). Angegeben ist jeweils die Spanne über ρ ∈ {adapter, 0.5, 1, 2}. Die Zufallsstarts der Baseline sind nur mit `--seed` reproduzierbar; ohne `--seed` schwanken ihre Werte von Lauf zu Lauf. Für `small` wurde deshalb `--seed 0` verwendet, für SimBench `--seed 1`.

**Gleiche Tiefe p = 3** (beide 10 Starts, 300 Iterationen):

| Instanz / Gewichte                | Ansatz           | P(zulässig) | P(opt)      | Approx.   |
| --------------------------------- | ---------------- | ----------- | ----------- | --------- |
| `small` Cost priority             | QUBO-QAOA        | 0.36–0.43   | 0.006–0.011 | 0.73–0.77 |
|                                   | Prog-QAOA X      | 0.951       | 0.030       | 0.855     |
|                                   | Prog-QAOA Grover | 1.000       | 0.071       | 0.929     |
| `small` Overload priority         | QUBO-QAOA        | 0.36–0.47   | 0.009–0.012 | 0.76–0.77 |
|                                   | Prog-QAOA X      | 0.944       | 0.031       | 0.833     |
|                                   | Prog-QAOA Grover | 1.000       | 0.071       | 0.929     |
| `small` Switching priority        | QUBO-QAOA        | 0.36–0.46   | 0.004–0.014 | 0.72–0.77 |
|                                   | Prog-QAOA X      | 0.949       | 0.041       | 0.856     |
|                                   | Prog-QAOA Grover | 1.000       | 0.071       | 0.929     |
| SimBench seed 1 (1,0,100,100)     | QUBO-QAOA        | 0.49–0.61   | 0.014–0.015 | 0.55–0.61 |
|                                   | Prog-QAOA X      | 0.925       | 0.054       | 0.753     |
|                                   | Prog-QAOA Grover | 1.000       | 0.076       | 0.972     |

Zum Vergleich die gleichverteilten Startzustände bei eindeutigem Optimum:

| Startzustand | P(zulässig) | P(opt) |
| --- | --- | --- |
| One-Hot | 49/4096 = 1.2 % | 0.02 % |
| binär (X) | 49/256 = 19 % | 0.4 % |
| Grover | 100 % | 2 % |

Ein großer Teil des Vorsprungs der X-Variante kommt also schon aus der kompakteren Kodierung: Es gibt weniger unzulässige Bitfolgen, die eine Strafe erst „wegdrücken“ muss.

**Gleiches Gatter-Budget.** Eine QUBO-Schicht ist 20–45× billiger, QUBO-QAOA könnte also tiefer laufen. Scan auf `small` Overload priority:
- QUBO-QAOA mit ρ = 2, 5 Starts, 1000 Iterationen;
- Prog-QAOA mit 10 Starts, 300 Iterationen.

Gatter nach Zerlegung, Grover inklusive einmaliger Zustandspräparation:

| Ansatz           |  p | Gatter gesamt | P(zulässig) | P(opt) | Approx. |
| ---------------- | -: | ------------: | ----------- | ------ | ------- |
| QUBO-QAOA        |  1 |           144 | 0.180       | 0.004  | 0.756   |
|                  |  3 |           432 | 0.606       | 0.013  | 0.760   |
|                  |  5 |           720 | 0.714       | 0.018  | 0.767   |
|                  |  6 |           864 | 0.669       | 0.014  | 0.759   |
|                  |  9 |          1296 | 0.703       | 0.015  | 0.760   |
|                  | 12 |          1728 | 0.873       | 0.013  | 0.753   |
| Prog-QAOA X      |  1 |          3142 | 0.828       | 0.022  | 0.817   |
|                  |  2 |          6284 | 0.941       | 0.023  | 0.820   |
|                  |  3 |          9426 | 0.944       | 0.031  | 0.833   |
| Prog-QAOA Grover |  1 |          7207 | 1.000       | 0.038  | 0.864   |
|                  |  2 |         13268 | 1.000       | 0.062  | 0.914   |
|                  |  3 |         19329 | 1.000       | 0.071  | 0.929   |

- QUBO-QAOA wird mit wachsendem p zwar zulässiger, stagniert aber ab p ≈ 5 bei P(opt) ≤ 0.018 und Approx. ≈ 0.75–0.77.
- Schon eine einzelne Prog-QAOA-Schicht ist besser.
- Bei *exakt* gleichem Budget (QUBO mit p > 20) wurde nicht gemessen.

**Bewertung.**

- **Qualität pro Schicht:** Im idealen, rauschfreien Simulator ist Prog-QAOA klar überlegen. Es erreicht rund 2,5–6,5× höhere P(opt) als die Baseline mit ihrem besten ρ, fast oder vollständig zulässige Ausgaben und ein besseres Approximationsverhältnis, und das auf beiden Instanzen und für alle drei Gewichtsfälle.
- **Hardware-Kosten:** Pro Schicht braucht Prog-QAOA etwa 25–45× mehr CNOTs (1172 bzw. 2140 gegenüber 48). Auf `small` sind es außerdem mehr Qubits insgesamt (15 statt 12), weil Ancillas hinzukommen.
  - Bei CNOT-Fehlerraten um 10⁻² (grobe Annahme für heutige Hardware) wäre ein Prog-QAOA-Lauf praktisch vollständig verrauscht. Die QUBO-Schicht mit 48 CNOTs ist dagegen ausführbar.
  - Routing-/SWAP-Overhead ist in keinem der beiden Ansätze mitgezählt.
- **Fazit:** Als Algorithmus ist Prog-QAOA konkurrenzfähig bis überlegen. Für NISQ-Hardware ist es das (noch) nicht; es ist ein Kandidat für fehlerkorrigierte Rechner. Offen sind Läufe mit Rauschmodell, größere Instanzen und mehr Seeds. Hier lief nur ein Seed, und die QUBO-Werte schwanken mit ρ und mit den Zufallsstarts.

Reproduzieren (Baseline-Skript aus dem anderen Branch in ein temporäres Verzeichnis holen):

```bash
mkdir -p /tmp/qaoa_xmixer && git show origin/baseline-standard-x-mixer:qaoa_baseline.py > /tmp/qaoa_xmixer/qaoa_baseline.py
PYTHONPATH=examples env/bin/python /tmp/qaoa_xmixer/qaoa_baseline.py examples/legacy/instances/small.json --case "Overload priority" --mode rho --p 3 --rhos adapter 0.5 1 2 --seed 0 --log /tmp/qaoa_xmixer/log.jsonl
PYTHONPATH=examples env/bin/python /tmp/qaoa_xmixer/qaoa_baseline.py examples/legacy/instances/small.json --case "Overload priority" --mode pscan --pmax 12 --rho 2 --maxiter 1000 --starts 5 --seed 0 --log /tmp/qaoa_xmixer/log.jsonl
PYTHONPATH=examples env/bin/python /tmp/qaoa_xmixer/qaoa_baseline.py --simbench --seed 1 --gens 2 --states 3 --T 2 --mode rho --p 3 --rhos adapter 0.5 1 2 --log /tmp/qaoa_xmixer/log.jsonl
```

### Time to Solution (TTS)

P(opt) und Approx. messen nur die Qualität. Die Ansätze sind aber unterschiedlich tief, eine Prog-QAOA-Schicht ist z. B. 25–65× tiefer als eine QUBO-Schicht. Die TTS rechnet beides in eine Zahl um. Definition wie im IF-QAOA-Paper (Bucher et al., Phys. Rev. A 112, 062605, Gl. 26/27):

- T_p = L(p) · log(0,01) / log(1 − P(opt)): Schaltkreistiefe mal Zahl der Shots, bis das Optimum mit 99 % Sicherheit mindestens einmal gemessen wird.
- TTS* = min über p von T_p.
- L(p) ist die Tiefe des **vollständigen** Schaltkreises (Anfangszustand + p Schichten, inklusive Ancilla-Arithmetik) nach Zerlegung in CNOT + Ein-Qubit-Gatter (`resources.DepthModel`).
  - Für p ≤ 4 wird L(p) exakt gezählt, darüber mit dem mittleren Zuwachs der letzten zwei Schichten hochgerechnet. Benachbarte Schichten überlappen um einige Zeitschritte, beim QUBO wechseln sich die Zuwächse ab (+29, +37, …).
  - Abweichung der Hochrechnung laut Tests: unter 1 % (Prog-QAOA) bzw. 3 % (QUBO).
- **Zufalls-Baseline (p = 0):** Nur den Anfangszustand messen. Bei X ist das |+⟩ (zufällige Bitfolge, Tiefe 1), bei Grover U_feas (zufälliger zulässiger Fahrplan, Tiefe 434).
- Abweichung vom Paper: Bei P(opt) > 0,99 wird mit mindestens 1 Shot gerechnet.
- Jede Tiefe aus `--p` bekommt zusätzlich einen Start, der aus den Winkeln der vorherigen Tiefe interpoliert wird (INTERP, Zhou et al. 2020).

`small` Overload priority (1,0,100,100), 10 Starts + Warmstart, COBYLA 300 Iterationen:

|  p | X: P(opt) | X: L(p) | X: TTS    | Grover: P(opt) | Grover: L(p) | Grover: TTS |
| -: | --------: | ------: | --------: | -------------: | -----------: | ----------: |
|  0 |    0.0039 |       1 | **1 177** |         0.0204 |          434 |   9.7·10⁴ |
|  1 |    0.0218 |   1 661 | 3.5·10⁵   |         0.0382 |        3 419 |   4.0·10⁵ |
|  2 |    0.0229 |   3 302 | 6.6·10⁵   |         0.0616 |        6 404 |   4.6·10⁵ |
|  3 |    0.0234 |   4 943 | 9.6·10⁵   |         0.0711 |        9 389 |   5.9·10⁵ |
|  4 |    0.0259 |   6 584 | 1.2·10⁶   |         0.0781 |       12 374 |   7.0·10⁵ |
|  6 |    0.0616 |   9 866 | 7.1·10⁵   |         0.1096 |       18 344 |   7.3·10⁵ |
|  8 |    0.1020 |  13 148 | 5.6·10⁵   |         0.1378 |       24 314 |   7.6·10⁵ |

SimBench seed 1 (n=2, k=3, T=2, Gewichte 1,0,100,100): TTS* = 5.7·10⁵ (X, p = 1, L = 2 706) bzw. 3.9·10⁵ (Grover, p = 1, L = 4 482). Zufalls-Baseline wie oben: 1 177 bzw. 9.7·10⁴.

QUBO-Baseline auf `small` Overload priority: P(opt) aus dem p-Scan oben (ρ = 2, gerundet), L(p) exakt gezählt:

|  p | P(opt) | L(p) | TTS     |
| -: | -----: | ---: | ------: |
|  1 |  0.004 |   65 | 7.5·10⁴ |
|  3 |  0.013 |  125 | **4.4·10⁴** |
|  5 |  0.018 |  180 | 4.6·10⁴ |
| 12 |  0.013 |  390 | 1.4·10⁵ |

**Bewertung.**

- Auf diesen kleinen Instanzen ist **Zufallsziehen am schnellsten**. 256 Bitfolgen bzw. 49 zulässige Fahrpläne findet man durch Raten mit rund 1 200 bzw. 220 Shots.
  - QAOA hebt P(opt) zwar um das 5- bis 25-Fache, eine Schicht kostet aber 1 700–4 000 Gatterschichten.
- Die **QUBO-Baseline** hat die beste TTS* aller QAOA-Varianten (4.4·10⁴), etwa 8–9× besser als Prog-QAOA (3.5·10⁵ bzw. 4.0·10⁵). Grund ist ihre geringe Tiefe, nicht ihre Qualität. Sie liegt aber immer noch rund 40× hinter dem Zufallsziehen.
- Bei Prog-QAOA ist TTS* jeweils bei p = 1 am kleinsten. Bei Grover liegt sie nur gut 4× über dem Zufallsziehen über U_feas (9.7·10⁴). Mehr Schichten verbessern P(opt), aber nicht stark genug, um die zusätzliche Tiefe auszugleichen.
- Aussagekräftig wird die TTS erst bei **größeren Instanzen**: Die Zufalls-TTS wächst dort mit der Zahl der Fahrpläne (exponentiell), die Schaltkreistiefe nur polynomiell. Die Skalierung zeigt der nächste Abschnitt.
- Routing/SWAP-Overhead und Rauschen sind in L(p) nicht enthalten.

```bash
python prog_qaoa.py ../legacy/instances/small.json --case "Overload priority" --p 1 2 3 4 6 8 --tts --log tts.jsonl
python prog_qaoa.py --simbench --seed 1 --gens 2 --states 3 --T 2 --p 1 2 3 4 6 8 --tts --log tts.jsonl
```

Die vollständigen Ausgaben beider Läufe (mit `--resources`) liegen in `docs/results/prog_qaoa/doc_runs/` (`small_fix.txt`, `sb_fix.txt`).

Mit `--log` enthält jede Zeile `depth`, `TTS` und `qubo_depth` (L(p) der QUBO-Baseline, für deren TTS mit dem P(opt) aus dem Baseline-Branch); p = 0 ist die Zufalls-Baseline.

### TTS-Skalierung (wie Fig. 5 im IF-QAOA-Paper)

![TTS-Skalierung](figures/prog_qaoa/15_tts.png)

**Setup** (`tts_scan.py`, Daten in `docs/results/prog_qaoa/tts_scan.jsonl`):

- **Instanzen:** SimBench-Seeds 1–10 je Familie, gecacht unter `examples/prog_qaoa/instances/`. Fünf Familien:
  - n2_k3_T2, n2_k3_T4,
  - die drei Team-Größen n3_k3_T2 (eine Anlage mehr), n2_k3_T3 (ein Zeitschritt mehr) und n2_k5_T2 (mehr Stufen).
  - Viele Seeds wählen dieselben Generatoren und Leitungen; sie unterscheiden sich dann nur in den Kosten.
  - Die Leitungsgrenzen M weichen leicht von den Instanz-Dateien im Branch `compare-diff-qaoa` ab (gleiches Format, aber anderer Power-Flow-Stand). Für einen gemeinsamen Vergleich mit dem Team: `--instances` mit den Team-Dateien.
- **Gewichte:** 1:0:100:100 (mit `--weights` änderbar; `plot_tts.py --weights` wählt den Lauf aus).
- **Optimierung:** p ∈ {1, 2, 3, 4, 6, 8}, 3 Starts + Warmstart je p, COBYLA 300 Iterationen. Optimiert wird ⟨f⟩, nicht P(opt).
- **Panels:**
  - (a) Median-TTS je Familie gegen p; p = 0 ist die Zufalls-Baseline.
  - (b) TTS* gegen die Problemgröße: Median mit Interquartilsabstand, dazu ein Exponential-Fit a·b^N über alle Instanzen. Die x-Achse zählt One-Hot-Qubits n·k·T wie die QUBO-Ansätze im Team (`--x data` bzw. `--x schedules` für Daten-Qubits bzw. log₂ der Fahrplananzahl). Familien gleicher Größe (n2_k3_T3 und n3_k3_T2, je 18) werden zusammengefasst.
  - (c) TTS* von X gegen Grover je Instanz.

| Familie  | One-Hot / Daten-Qubits | Fahrpläne (zulässig) | Variante | L(1)   | Median TTS* | Zufall (p = 0) | P(opt) p = 0 → p = 8 |
| -------- | ---------------------: | -------------------: | -------- | -----: | ----------: | -------------: | -------------------- |
| n2_k3_T2 | 12 / 8                 |       81 (49)        | X        |  2 706 |     6.6·10⁵ |        1.2·10³ | 0.0039 → 0.074 |
|          |                        |                      | Grover   |  4 482 |     4.1·10⁵ |        9.7·10⁴ | 0.020 → 0.20   |
| n3_k3_T2 | 18 / 12                |      729 (343)       | X        |  3 345 |     5.3·10⁶ |        1.9·10⁴ | 0.00024 → 0.0029 |
|          |                        |                      | Grover   |  6 849 |     4.5·10⁶ |        6.8·10⁵ | 0.0029 → 0.026 |
| n2_k3_T3 | 18 / 12                |      729 (289)       | X        |  3 039 |     7.6·10⁶ |        1.9·10⁴ | 0.00024 → 0.012 |
|          |                        |                      | Grover   |  7 652 |     3.7·10⁶ |        1.1·10⁶ | 0.0035 → 0.039 |
| n2_k5_T2 | 20 / 12                |      625 (169)       | X        | 12 774 |     1.9·10⁷ |        1.9·10⁴ | 0.00024 → 0.0062 |
|          |                        |                      | Grover   | 28 889 |     1.3·10⁷ |        4.2·10⁶ | 0.0059 → 0.044 |
| n2_k3_T4 | 24 / 16                |    6 561 (1 681)     | X        |  4 297 |     8.7·10⁷ |        3.0·10⁵ | 0.000015 → 0.0012 |
|          |                        |                      | Grover   | 12 759 |     4.9·10⁷ |        1.0·10⁷ | 0.00059 → 0.0053 |

L(1) und P(opt) sind Mediane über die Seeds. Fit-Basen je One-Hot-Qubit (TTS* ∝ b^N): Prog-QAOA X 1.48, Prog-QAOA Grover 1.49, Zufall |+⟩ 1.56, Zufall U_feas 1.49. Tiefen ohne GlobalPhase-Barrieren gezählt (siehe „Ressourcen pro Schicht“).

**Beobachtungen.**

- **Zufallsziehen ist in allen Familien am schnellsten.**
  - Gegenüber |+⟩ liegen die QAOA-Varianten 160–1 000× zurück.
  - Gegenüber U_feas ist Grover 3–7× langsamer.
  - Grund: QAOA hebt P(opt) bei n2_k3_T4 um das 80-Fache (X) bzw. 9-Fache (Grover), eine Schicht kostet aber 4 300 bzw. 12 800 Gatterschichten.
- **Mehr Stufen sind für Prog-QAOA am teuersten.** n2_k5_T2 braucht 3-Bit-Register: Lookup-Phasen, Rampen- und Wertebereichs-Programm (Werte 5–7) sowie U_feas werden deutlich tiefer. L(1) steigt auf 12 800 (X) bzw. 28 900 (Grover), obwohl es dieselben 12 Daten-Qubits sind wie bei n3_k3_T2 und n2_k3_T3.
- **Eine Anlage mehr oder ein Zeitschritt mehr** (beide 729 Fahrpläne) kosten ähnlich viel. Grover liegt bei beiden knapp vorn (4.5·10⁶ bzw. 3.7·10⁶ gegenüber 5.3·10⁶ bzw. 7.6·10⁶ für X).
- **Die Steigungen unterscheiden sich kaum.** Zufall |+⟩ wächst je One-Hot-Qubit wie 1.56^N, Prog-QAOA wie 1.48–1.49^N. Mit fünf Familien ist das keine belastbare Aussage über einen Schnittpunkt.
- **Grover ist bei 42 von 50 Instanzen schneller als X** (Panel c). Sein Vorsprung kommt fast vollständig aus dem zulässigen Startzustand: Seine Fit-Basis entspricht der von Zufall über U_feas.
- **TTS* liegt bei kleinem p.** Grover ist fast immer bei p = 1 am besten. Bei X wandert das Optimum mit der Größe zu p = 2–6, weil dort die Zulässigkeit erst aufgebaut werden muss.
- **Offen:**
  - Die anderen Verfahren des Teams (QUBO-Baseline, GM-QAOA, IF-QAOA) auf denselben Instanz-Dateien.
  - Andere Gewichtungen.
  - Mehr Starts und P(opt)- statt ⟨f⟩-Optimierung.

```bash
python tts_scan.py --sizes 2x2 2x3 2x4 --seeds 1-10 --jobs 12          # ca. 45 min auf 16 Kernen
python tts_scan.py --sizes 3x2 --states 3 --seeds 1-10 --jobs 8         # n3_k3_T2
python tts_scan.py --sizes 2x2 --states 5 --seeds 1-10 --jobs 8         # n2_k5_T2
python tts_scan.py --instances ../benchmarks/n3_k3_T2 --weights 1 1 100 100   # Team-Dateien, andere Gewichte
python plot_tts.py                                                      # -> docs/figures/prog_qaoa/15_tts.png
python plot_tts.py --weights 1 1 100 100 --x data --out tts_w.png
```

`tts_scan.py` ist fortsetzbar: Bereits vorhandene (Instanz-Datei, Variante, Gewichte) im JSONL werden übersprungen. Jede Zeile enthält Familie, Quelldatei, Gewichte, Daten- und One-Hot-Qubits, Fahrplananzahl, P(opt), Tiefe L(p) und TTS. Damit können die Ergebnisse direkt mit denen des Teams zusammengeführt werden.

---

## GPU-Simulation (CUAOA-Fork)

Feedback des Betreuers: Für größere Instanzen soll Prog-QAOA nicht als Schaltkreis mit Hilfsqubits simuliert werden, sondern wie in CUAOA (Stein et al., CUDA-basierter QAOA-Simulator):

- die Kosten-Diagonale einmal berechnen,
- dann alles auf der GPU rechnen (Zustandsvektor, Erwartungswert, Adjoint-Gradienten, L-BFGS).

Weil jedes Prog-QAOA-Programm seine Ancillas zurückrechnet, ist der Phasenoperator auf den Daten-Qubits genau diag(e^{−iγ f(z)/scale}). Das passt direkt.

**Fork** (`external/cuaoa/`, Details in `external/cuaoa/FORK.md`):

- **Das Problem:** Upstream-CUAOA baut die Diagonale nur aus einem Polynom (QUBO bzw. Terme höherer Ordnung). Prog-QAOA-Programme (Vergleicher, Flags, Quadrate von Summen) sind kein kurzes Polynom.
- **Die Lösung:** Der Fork ergänzt `pycuaoa.set_cost_diagonal(handle, diag)`. Die Diagonale (Länge 2^N) wird einmal von der CPU auf die GPU kopiert. Danach überspringt CUAOA die Polynom-Auswertung, alles andere bleibt unverändert.
- **Betroffene Schichten:** CUDA/C++ (`diagonal.cpp`, `handle.hpp`, `functions.cu`), Rust-FFI, PyO3 und `.pyi`.
- **Makefile:** Die GPU-Architektur ist über `CUDA_ARCH` einstellbar; upstream war `sm_86` fest eingetragen.

**Backend** (`examples/prog_qaoa/cuaoa_backend.py`):

- `CuaoaSimulator` hat dieselbe Schnittstelle wie `prog_qaoa.Simulator` und zusätzlich L-BFGS auf der GPU (`local_optimize`). `prog_qaoa.optimize` nutzt es statt COBYLA, mit denselben Startpunkten (Linear-Ramp, Zufall, Warmstart).
- **Konventionen:** CUAOA rechnet e^{+iγh}, Prog-QAOA e^{−iγf}. Das Backend setzt deshalb γ_CUAOA = −γ.
- Die Bit-Reihenfolge spielt keine Rolle, weil der X-Mixer auf alle Qubits gleich wirkt.
- **Nur Variante X:** CUAOA kennt keinen Grover-Mixer, Grover bleibt auf der CPU.

```bash
python prog_qaoa.py ../legacy/instances/small.json --variant x --p 1 2 3 4 --tts --backend cuaoa
python tts_scan.py --sizes 2x4 2x5 2x6 --seeds 1-10 --variants x --backend cuaoa --jobs 2
```

**Stand und Tests:**

- `test_cuaoa_backend.py` prüft das Backend gegen einen NumPy-Nachbau der CUAOA-API. Der Nachbau verwendet dieselben Konventionen wie die CUDA-Kernels (e^{+iγh}, RX = e^{−iβX}, Bit q = Qubit q).
- Geprüft werden: Zustand, Erwartungswert, Gradient in Prog-QAOA-Konvention, Optimierer-Ergebnis und Handle-Freigabe.
- **Auf der GPU gebaut und geprüft** (CIP-Pool, NVIDIA GeForce RTX 2060 SUPER, 8 GB, `CUDA_ARCH=sm_75`, CUDA 12.6, custatevec 1.15.1). `check_cuaoa.py` auf 8, 12 und 18 Daten-Qubits: Zustand GPU = CPU (Überlapp 1,0), Adjoint-Gradient gegen finite Differenzen ≤ 1,4·10⁻⁹, L-BFGS läuft. Ein Erwartungswert ist bei 12 Qubits 6,5× und bei 18 Qubits 47× schneller als NumPy.

**GPU-Scan** (`gpu_scan.py`): Auf den GPU-Knoten soll keine hohe CPU-Last entstehen. Deshalb ist der Lauf dreigeteilt:

1. `prepare` (lokal, CPU): je Instanz die Diagonale f/scale, die Indizes der zulässigen Zustände und ihre exakte Zielfunktion als `.npz`.
2. `run` (GPU, Slurm-Array): Optimierung mit CUAOA für p = 1…10, 5 Starts + Warmstart, L-BFGS ≤ 300 Iterationen; auf der CPU nur Dateien laden und P_opt, P(zulässig), Ratio aufsummieren. Mit `--warm-from` zählen Tiefen aus einem früheren Lauf als erledigt, und die größte davon startet die nächste: So kamen p = 6…10 (Jobs 249272 und 249476) auf den Lauf mit p = 1…5 (Job 246612).
3. `merge` (lokal): Shards zusammenführen, Knoten/GPU/Slurm-Job und Laufzeiten ergänzen, Tiefe L(p) und TTS nachzählen. Die parallelen Tiefen kommen von `tts_parallel.py --scan`, die Plots von `plot_gpu.py`, `plot_variants.py` und `plot_depth.py`. Kommen zu einer Instanz neue Tiefen hinzu, muss `tts_parallel.py` in eine leere Datei schreiben, denn es überspringt Instanzen, die schon in `--out` stehen.

Daten: `docs/results/prog_qaoa/gpu_scan.jsonl` (eine Zeile je Instanz und p), `gpu_scan_meta.json` (Commit, Einstellungen, GPUs, Slurm-Jobs, Paketversionen, Laufzeiten), `docs/results/prog_qaoa_parallel/gpu_scan.jsonl`. Instanzen: die Team-Instanzen aus `instances/benchmarks/` (8 und 12 Daten-Qubits, 34 Stück, davon 7 × n3_k4_T2 mit dem Team-Generator neu erzeugt) und eigene SimBench-Instanzen mit k = 3 bis 24 Daten-Qubits (n2_k3_T4 bis T6, n3_k3_T3/T4, n4_k3_T3). Bei den eigenen sind nur Seeds mit verschiedenem Netz dabei (4–5 je Größe). Gewichte 1:0:100:100, nur Variante X.

![GPU-Scan](figures/prog_qaoa/17_gpu_scan.png)

| Daten-Qubits | Instanzen | P(opt) Raten | P(opt) p = 5 | P(opt) p = 10 | P(zulässig) p = 10 | TTS* seq. | TTS* parallel | TTS Raten | seq. / Raten | parallel / Raten | GPU-Zeit je Instanz |
| -----------: | --------: | -----------: | -----------: | ------------: | -----------------: | --------: | ------------: | --------: | -----------: | ---------------: | ------------------: |
|            8 |         8 |      3,9·10⁻³ |      4,8·10⁻² |       6,7·10⁻² |               1,00 |   5,9·10⁵ |       3,0·10⁵ |   1,2·10³ |         498× |             257× |                21 s |
|           12 |        26 |      2,4·10⁻⁴ |      5,8·10⁻³ |       4,8·10⁻³ |               0,99 |   1,1·10⁷ |       4,4·10⁶ |   1,9·10⁴ |         604× |             236× |                32 s |
|           16 |         4 |      1,5·10⁻⁵ |      1,6·10⁻³ |       3,5·10⁻³ |               0,99 |   6,2·10⁷ |       1,7·10⁷ |   3,0·10⁵ |         204× |              56× |                81 s |
|           18 |         5 |      3,8·10⁻⁶ |      1,3·10⁻⁴ |       8,8·10⁻⁶ |               0,99 |   2,4·10⁸ |       7,1·10⁷ |   1,2·10⁶ |         198× |              59× |               5 min |
|           20 |         4 |      9,5·10⁻⁷ |      1,4·10⁻⁴ |       2,1·10⁻⁴ |               1,00 |   6,5·10⁸ |       1,5·10⁸ |   4,8·10⁶ |         134× |              32× |              20 min |
|           24 |        14 |      6,0·10⁻⁸ |      2,6·10⁻⁵ |       3,1·10⁻⁵ |               0,99 |   4,4·10⁹ |       1,1·10⁹ |   7,7·10⁷ |          56× |              14× |             6,6 h |

Mediane über die Instanzen, TTS* = Minimum über p = 1…10. „Parallel“ = ein Akkumulator je Zeitschritt (`slice`). GPU-Zeit für alle zehn Tiefen zusammen. Bei 12 Qubits sind gegenüber dem ersten Lauf die 7 n3_k4_T2-Instanzen dazugekommen; ihr TTS ist höher, daher der größere Median.

- **P(Optimum)** liegt deutlich über dem Raten: bei p = 10 17× bei 8 und gut 500× bei 24 Daten-Qubits. Von p = 5 auf p = 10 steigt P(opt) aber nicht überall, siehe unten (Abschnitt „Größere Tiefe“). Bei 18 Qubits fällt der Median sogar auf das Doppelte des Ratens. Die Streuung über die Instanzen ist groß, bei 24 Qubits fast drei Größenordnungen.
- **TTS*:** Raten bleibt bis 24 Qubits vorn, der Abstand schrumpft aber stetig: sequentiell von etwa 500× auf 56×, parallel von etwa 260× auf 14×. Gegenüber p ≤ 5 sinkt TTS* nur um 0–14 %. Ob und wo sich die Kurven kreuzen, lässt sich aus sechs Größen mit wenigen Instanzen nicht belastbar vorhersagen.
- **GPU-Zeit** wächst ab 16 Qubits etwa wie 2^N. Darunter dominiert der feste Aufwand je Aufruf. p = 1…5 (54 Instanzen) brauchte auf 4 GPUs 2:10–3:23 h. p = 6…10 kostet rund 7-mal so viel: Jede Schicht kostet proportional zu p, und L-BFGS braucht mit mehr Winkeln mehr Aufrufe. Eine 24-Qubit-Instanz brauchte dafür 5,6–6,6 h, sodass drei von sieben Array-Tasks am 12-h-Limit abbrachen und neu eingereicht wurden (Job 249476).
- **L-BFGS (GPU) gegen COBYLA (CPU)** auf den Team-Instanzen, P(opt) bei p = 5, Median: n2_k3_T2 0,048 / 0,045, n2_k5_T2 0,0084 / 0,0083, n3_k3_T2 0,0073 / 0,0020, n2_k3_T3 0,0043 / 0,0065. Kein Optimierer ist durchweg besser.

**Grenzen:**

- **Diagonale auf der CPU:** Sie wird mit `programs.phase` über alle 2^N Zustände berechnet und braucht dabei rund 2^N × Register × 8 Byte. Bei N = 24 sind das etwa 1,6 GB. Die Diagonale direkt auf der GPU zu berechnen (Hinweis des Betreuers) ist offen.
- **Weitere CPU-Teile:** Metriken, Enumeration der zulässigen Fahrpläne und das Zählen der Schaltkreistiefe für die TTS bleiben auf der CPU. Die Tiefenzählung mit PennyLane wird ab N ≈ 20 der langsamste Teil.
- **GPU-Speicher:** Zustand (16 B) plus Diagonale (8 B) plus Gradienten-Puffer (16 B) pro Basiszustand. Mit 24 GB passen etwa N = 29. Gemessen auf der RTX 2060 SUPER (8 GB): 0,9 GB bei N = 24, also wären dort etwa N = 27 möglich. Bei p = 10 und 27 Qubits wären es aber etwa 8 × 6,6 h ≈ 2 Tage je Instanz; deshalb endet X bei 24 Qubits.
- **Optimierer:** L-BFGS statt COBYLA. Die Ergebnisse sind deshalb nicht 1:1 mit den CPU-Läufen oben vergleichbar.

## Grover im zulässigen Unterraum (`subspace.py`)

CUAOA kennt keinen Grover-Mixer. Der Grover-Variante hilft eine GPU aber ohnehin kaum, denn ihr Zustand verlässt den zulässigen Unterraum nie:

- Der Startzustand ist die Gleichverteilung über die F zulässigen Fahrpläne (Rampe und z < k).
- Der Phasenoperator ist diagonal und ändert den Träger nicht.
- Der Mixer e^{−iβ|ψ₀⟩⟨ψ₀|} addiert nur Vielfache von |ψ₀⟩.

Es genügt also ein Vektor über die F zulässigen Fahrpläne statt über alle 2^N Basiszustände. F ist die Zahl der Rampen-Pfade eines Generators hoch n, z. B. 83 521 statt 2²⁴ ≈ 16,8 Mio. bei n = 4, k = 3, T = 3.

`GroverSubspace`:
- zählt die zulässigen Fahrpläne direkt auf (Rampen-Pfade je Generator, kartesisches Produkt), ohne die 2^N Basiszustände zu durchlaufen;
- berechnet die Phase f/scale nur auf ihnen (`RedispatchPrograms(..., support_only=True)`), mit scale = Standardabweichung über die zulässigen Zustände, also derselben Normierung wie bisher;
- berechnet die exakte Zielfunktion vektorisiert, in der Summationsreihenfolge von `RedispatchInstance.evaluate`;
- liefert den exakten Gradienten mit der Adjoint-Methode (eine Vorwärts- und eine Rückwärtsrechnung, beide Generatoren diag(f) und |ψ₀⟩⟨ψ₀| sind einfach) und optimiert mit L-BFGS-B.

**Tests** (`test_subspace.py`, 4 Instanzen): Träger und exakte Zielfunktion stimmen mit `encoding.exact_objective` überein, scale und Phase mit `RedispatchPrograms`, Zustand und Erwartungswert mit `prog_qaoa.Simulator` (Abweichung ≤ 10⁻¹²), ebenso die Metriken. Der Gradient stimmt mit finiten Differenzen überein. Zusätzlich liefern die optimierten Winkel des früheren CPU-Laufs (`benchmarks_p5.jsonl`, n3_k3_T2) im Unterraum dasselbe P_opt (Abweichung 2·10⁻¹⁷).

**Lauf** (`grover_scan.py`, lokal auf der CPU): dieselben 61 Instanzen wie der GPU-Scan und 14 größere, die nur Grover rechnet (n5_k3_T3 und n3_k3_T5 mit 30, n4_k3_T4 mit 32 Daten-Qubits, F bis 2,8 Mio.). p = 1…10, 5 Starts + Warmstart, L-BFGS-B. Für p = 1…5 braucht eine 24-Qubit-Instanz 30–90 s (X auf der GPU: rund 48 min). Bis p = 10 brauchen 30 Qubits 1,2–2,1 h und 32 Qubits 3–4,4 h je Instanz. Die gespeicherten `seconds` sind Wanduhrzeit; bei den ersten vier n5_k3_T3-Instanzen (16,5 h) lief gleichzeitig ein zweiter Scan und der Rechner war zeitweise im Ruhezustand, diese Zeiten sind also zu hoch. Daten: `docs/results/prog_qaoa/grover_subspace.jsonl`, parallele Tiefen in `docs/results/prog_qaoa_parallel/grover_subspace.jsonl`, Plot `plot_variants.py`.

![X gegen Grover](figures/prog_qaoa/18_x_vs_grover.png)

| Daten-Qubits | Instanzen X / Grover | P(opt) p = 10 X / Grover | TTS* seq. X / Grover | TTS* parallel X / Grover | TTS Raten \|+⟩ / U_feas | Grover seq. / U_feas |
| -----------: | -------------------: | -----------------------: | -------------------: | -----------------------: | ----------------------: | -------------------: |
|            8 |                8 / 8 |          6,7·10⁻² / 0,13 |    5,9·10⁵ / 4,0·10⁵ |        3,0·10⁵ / 3,0·10⁵ |       1,2·10³ / 9,7·10⁴ |                 4,1× |
|           12 |              26 / 26 |      4,8·10⁻³ / 3,5·10⁻² |    1,1·10⁷ / 7,2·10⁶ |        4,4·10⁶ / 5,2·10⁶ |       1,9·10⁴ / 1,9·10⁶ |                 3,8× |
|           16 |                4 / 4 |      3,5·10⁻³ / 9,2·10⁻³ |    6,2·10⁷ / 4,9·10⁷ |        1,7·10⁷ / 3,9·10⁷ |       3,0·10⁵ / 9,9·10⁶ |                 5,0× |
|           18 |                5 / 5 |      8,8·10⁻⁶ / 4,3·10⁻³ |    2,4·10⁸ / 1,3·10⁸ |        7,1·10⁷ / 9,8·10⁷ |       1,2·10⁶ / 2,0·10⁷ |                 6,5× |
|           20 |                4 / 4 |      2,1·10⁻⁴ / 2,1·10⁻³ |    6,5·10⁸ / 3,5·10⁸ |        1,5·10⁸ / 2,8·10⁸ |       4,8·10⁶ / 7,7·10⁷ |                 4,5× |
|           24 |              14 / 14 |      3,1·10⁻⁵ / 2,9·10⁻⁴ |    4,4·10⁹ / 3,3·10⁹ |        1,1·10⁹ / 2,7·10⁹ |       7,7·10⁷ / 4,1·10⁸ |                 8,2× |
|           30 |                – / 9 |             – / 2,1·10⁻⁵ |         – / 7,9·10¹⁰ |             – / 6,3·10¹⁰ |            – / 5,6·10⁹ |                  14× |
|           32 |                – / 5 |             – / 6,9·10⁻⁶ |         – / 2,4·10¹¹ |             – / 2,0·10¹¹ |           – / 1,7·10¹⁰ |                  14× |

Mediane über die Instanzen, TTS* = Minimum über p = 1…10. Der TTS des Ratens über U_feas enthält die Tiefe der Zustandspräparation.

- **P(opt):** Grover liegt bei allen Größen über X, aber nur 6–30× über seinem eigenen Raten (U_feas). X verstärkt gegenüber |+⟩ viel stärker, startet aber auch viel tiefer.
- **TTS* sequentiell:** Grover ist bei allen Größen etwas besser als X (1,2–1,9×).
- **TTS* parallel:** Ab 12 Daten-Qubits ist X besser als Grover, bei 24 Qubits 2,4×. Die Parallelisierung hilft X viel mehr (bis 4×) als Grover (≈ 1,3×), weil bei Grover der Mixer mit zweimal U_feas je Schicht die Tiefe bestimmt.
- **Raten bleibt vorn:** |+⟩-Raten hat überall den kleinsten TTS, weil seine Tiefe 1 ist. Grover bleibt 4–8× hinter dem Raten über U_feas bis 24 Qubits und 14× bei 30 und 32 Qubits; der Abstand wächst also mit der Größe. Bei X schrumpft der Abstand zum Raten über |+⟩ mit der Größe (siehe GPU-Scan).
- **Größere Instanzen:** Für Grover ist nicht mehr die Simulation die Grenze (32 Qubits in wenigen Stunden auf dem Laptop), sondern die Tiefenzählung mit PennyLane und die Prüfung der Festkomma-Auflösung über k^n Konfigurationen je Zeitscheibe.

## Größere Tiefe p (bis 10)

Beide Varianten wurden auf allen Instanzen bis p = 10 optimiert, jeweils mit Warmstart aus p − 1 (`plot_depth.py`).

![P(opt) und TTS über p](figures/prog_qaoa/19_depth_scan.png)

| Daten-Qubits | X: Ratio p = 5 → 10 | X: P(opt) p = 5 → 10 | X: P(opt) gefallen | Grover: Ratio p = 5 → 10 | Grover: P(opt) p = 5 → 10 |
| -----------: | ------------------: | -------------------: | -----------------: | -----------------------: | ------------------------: |
|            8 |       0,844 → 0,962 |  4,8·10⁻² → 6,7·10⁻² |              1 / 8 |            0,986 → 0,993 |             0,11 → 0,13 |
|           12 |       0,886 → 0,947 |  5,8·10⁻³ → 4,8·10⁻³ |             9 / 26 |            0,964 → 0,982 |     2,2·10⁻² → 3,5·10⁻² |
|           16 |       0,905 → 0,948 |  1,6·10⁻³ → 3,5·10⁻³ |              0 / 4 |            0,954 → 0,975 |     4,4·10⁻³ → 9,2·10⁻³ |
|           18 |       0,810 → 0,861 |  1,3·10⁻⁴ → 8,8·10⁻⁶ |              4 / 5 |            0,946 → 0,973 |     2,2·10⁻³ → 4,3·10⁻³ |
|           20 |       0,905 → 0,933 |  1,4·10⁻⁴ → 2,1·10⁻⁴ |              2 / 4 |            0,937 → 0,960 |     1,0·10⁻³ → 2,1·10⁻³ |
|           24 |       0,865 → 0,914 |  2,6·10⁻⁵ → 3,1·10⁻⁵ |             5 / 14 |            0,949 → 0,969 |     1,4·10⁻⁴ → 2,9·10⁻⁴ |
|           30 |                   – |                    – |                  – |            0,951 → 0,970 |     9,2·10⁻⁶ → 2,1·10⁻⁵ |
|           32 |                   – |                    – |                  – |            0,954 → 0,967 |     3,6·10⁻⁶ → 6,9·10⁻⁶ |

Mediane; „Ratio“ = Approximationsverhältnis (Erwartungswert relativ zum Optimum), „P(opt) gefallen“ = Instanzen mit P(opt, 10) < P(opt, 5).

- **Erwartungswert:** Das Approximationsverhältnis steigt von p = 5 auf p = 10 bei jeder Instanz beider Varianten. Optimierer und Warmstart funktionieren also auch bei größerem p.
- **Grover:** P(opt) steigt bei allen 75 Instanzen, von p = 5 auf p = 10 um den Faktor 1,03–2,8 (Median je Größe 1,2–2,3). Die Kurven in (b) sind glatt und haben bis p = 10 nicht gesättigt.
- **X:** P(opt) fällt bei 21 von 61 Instanzen zwischen p = 5 und p = 10, obwohl der Erwartungswert besser wird. L-BFGS minimiert den Erwartungswert; mit mehr Schichten verteilt der X-Mixer Gewicht auf viele fast optimale Fahrpläne, nicht unbedingt auf das eine Optimum. Am stärksten bei 18 Qubits (4 von 5 Instanzen). Für TTS zählt aber nur P(opt).
- **TTS:** Weil die Tiefe L(p) linear mit p wächst, P(opt) aber langsamer, lohnt sich größeres p für TTS kaum. TTS* (Median) sinkt von p ≤ 5 auf p ≤ 10 um höchstens 14 % (X) bzw. 8 % (Grover), oft gar nicht. Die beste Tiefe (Median über die Instanzen) ist meist p = 1; bei X mit 16–24 Qubits p = 4–6, bei Grover mit 30 Qubits p = 10. Raten bleibt bei allen Größen vorn (alle Kurven in (c, d) über 1).
- **Folgerung:** Wenn das Ziel P(opt) bzw. TTS ist, sollte der Optimierer auch darauf zielen, z. B. CVaR oder die Wahrscheinlichkeit der besten Zustände statt des Erwartungswerts. Das ist offen.

---

## Einschränkungen

- **Festkomma**: O ist exakt, weil das Kriterium auf allen k^n Konfigurationen einer Zeitscheibe geprüft wird. Für große n (k^n > 2·10⁶) fällt `choose_sum` auf eine Schranke ohne Prüfung zurück, und `report()` weist darauf hin. D ist bei reellen Daten nur bis `--d-tol` genau. Das betrifft nur die Phase; Samples werden immer exakt mit `evaluate` bewertet.
- **Simulation**: QAOA wird diagonal-äquivalent simuliert. Der volle Schaltkreis wird nur bis `max_wires = 22` per Statevector geprüft.
- **Grover-Mixer**: Er kostet pro Schicht 2× die Zustandspräparation. Ein Mixer pro Generator (Paper, Max-K-Cut) wäre billiger, verlässt aber die exakte GM-QAOA-Form.
- **Kein LNN/Swap-Netzwerk** (Paper, Abschn. 4.2). Die Programme laufen hier sequentiell auf einem gemeinsamen Akkumulator; das spart Qubits und kostet Tiefe. Eine parallelisierte Variante (Abschn. 4.1) steht in `examples/prog_qaoa_parallel/`, siehe `docs/prog-qaoa-parallel.md`.
- **MILP**: `gurobipy` ist in dieser Umgebung nicht installiert. Die Referenz ist die vollständige Enumeration.

## Ausführen

Umgebung (Python 3.12, aus dem Repo-Wurzelverzeichnis):

```bash
uv venv env --python 3.12
VIRTUAL_ENV=env uv pip install "numpy<2" scipy pennylane "simbench==1.4.0" "pandapower<3" "pandas<2.2" numba tqdm dimod dwave-samplers pytest matplotlib
```

Aus `examples/prog_qaoa/`:

```bash
python prog_qaoa.py ../legacy/instances/small.json --variant both --p 3 --verify --resources
python prog_qaoa.py --simbench --seed 1 --gens 2 --states 3 --T 2 --variant both --p 3 --verify --resources
python prog_qaoa.py ../legacy/instances/small.json --p 1 2 3 4 6 8 --tts --log tts.jsonl
python draw_circuits.py ../legacy/instances/small.json --trace
python -m pytest -q
```

| Option                                                   | Bedeutung                                        | Standard            |
| -------------------------------------------------------- | ------------------------------------------------ | ------------------- |
| `input` / `--simbench --seed --gens --states --T --grid` | Instanz wie in `qubo_adapter.py`                 | –                   |
| `--weights C W O D`, `--case`                            | Gewichte bzw. ein Fall aus der JSON              | alle Fälle der JSON |
| `--variant x\|grover\|both`                              | Mixer-Variante                                   | `both`              |
| `--p`, `--starts`, `--maxiter`                           | QAOA-Tiefe, Optimiererstarts, COBYLA-Iterationen | 3, 10, 300          |
| `--penalty`                                              | A = penalty × Spannweite von f (nur X)           | 1                   |
| `--d-tol`                                                | erlaubter relativer Fehler des Festkomma-D       | 10⁻³                |
| `--shots`                                                | Samples aus dem Endzustand                       | 1000                |
| `--verify`                                               | voller Schaltkreis vs. Simulator                 | aus                 |
| `--resources`                                            | Gatterzählung vs. QUBO-Baseline                  | aus                 |
| `--log`                                                  | Ergebnisse als JSON-Lines anhängen               | –                   |
