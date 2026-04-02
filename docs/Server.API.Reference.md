# ECDLP Server — API Reference
## Last Updated: 2026-03-31 (v2.3.8)

Documento di riferimento operativo per Claude. Contiene tutto il necessario per usare le API del server ECDLP senza dover rileggere il codice.

---

## Connessione al Server

| Parametro | Valore |
|-----------|--------|
| Host locale | `http://localhost:32754` |
| DNS pubblico | `http://solver.example.com` |
| Admin password | `<your-admin-password>` |
| Session TTL | 24 ore |

---

## Autenticazione

Tutte le route `/admin/*` richiedono un cookie di sessione. Il flusso è:

### Step 1 — Login (ottieni il cookie)
```bash
curl -c cookies.txt -X POST http://localhost:32754/admin/login \
  -d "password=<your-admin-password>"
```
- Il server risponde con redirect 303 + `Set-Cookie: admin_session=<token>`
- `cookies.txt` viene scritto da curl e riusato nelle chiamate successive
- TTL: 24 ore. Dopo, rieseguire il login.

### Step 2 — Usa il cookie per ogni chiamata admin
```bash
curl -b cookies.txt http://localhost:32754/admin/api/server-health
```

### Note su autenticazione
- Il cookie si chiama `admin_session`
- Il server usa `verify_session(token)` su ogni endpoint admin
- Rate limiting su login: tentativi multipli falliti → bloccato temporaneamente
- Sessioni scadute vengono purgate automaticamente

---

## Endpoint Pubblici (NO auth)

### GET `/api/status`
Stato globale completo del server. **Endpoint principale per monitoraggio.**

```bash
curl http://localhost:32754/api/status | python -m json.tool
```

**Risposta (campi chiave):**
```json
{
  "project": { ... },           // progetto attivo (to_dict())
  "workers": [ ... ],           // lista worker con id, name, gpu, speed, dp_sent, status
  "total_speed": 2870000000,    // somma raw speed worker attivi (it/s)
  "effective_speed": 2150000000,// actual_dp_rate * ITERS_PER_DP (effettivo)
  "active_workers": 4,
  "probability": 4.61,          // % probabilità collisione (birthday bound)
  "progress": 4.61,             // % verso sqrt(pi*N_eff/2) DP totali
  "eta_seconds": 2678400,       // ETA in secondi basata su dp_rate reale
  "efficiency": 75.0,           // actual_dp_rate / expected_dp_rate × 100
  "unique_dp": 8250000,         // DP unici in tabella
  "dp_rate": 63.8,              // DP/s effettivi (accettati dal server)
  "expected_dp_rate": 85.1,     // DP/s teorici da fleet speed
  "table_fill": 1.54,           // % riempimento hash table
  "projects_queue": [ ... ],
  "leaderboard": [ ... ],
  "activity": [ ... ]           // ultimi 30 eventi log
}
```

**Worker status:** `"active"` (heartbeat < 45s), `"idle"` (< 90s), `"offline"` (> 90s)

---

### GET `/api/projects`
Lista tutti i progetti (attivi e in coda).
```bash
curl http://localhost:32754/api/projects
```

---

### GET `/api/leaderboard`
Leaderboard pubblica (ordinata per total_iters DESC).
```bash
curl http://localhost:32754/api/leaderboard
```

---

### GET `/api/news`
Ultimi post news della dashboard.
```bash
curl http://localhost:32754/api/news
```

---

### GET `/api/chat[?after=<id>]`
Messaggi chat pubblica. Parametro `after` per polling incrementale.
```bash
curl "http://localhost:32754/api/chat?after=abc123ef"
```

---

### GET `/api/download-info`
Info sull'archivio di download (ZIP con solver).
```bash
curl http://localhost:32754/api/download-info
```

---

## Endpoint Admin (richiedono cookie)

### Monitoraggio

#### GET `/admin/api/server-health`
Health completo: RAM, disco, DP table stats.
```bash
curl -b cookies.txt http://localhost:32754/admin/api/server-health
```
**Risposta:**
```json
{
  "workers_online": 4,
  "uptime_hours": 48.3,
  "dp_table_capacity": 536870912,
  "dp_table_fill": 8250000,
  "dp_table_fill_pct": 1.54,
  "dp_table_ram_gb": 28.0,
  "disk_total_gb": 931.5,
  "disk_free_gb": 512.3,
  "disk_used_pct": 45.0,
  "leaderboard_entries": 6,
  "activity_log_size": 200
}
```

---

#### GET `/admin/api/collisions[?count=100]`
Ultime N collisioni (max 500). Mostra se resolved o no.
```bash
curl -b cookies.txt "http://localhost:32754/admin/api/collisions?count=50"
```
**Risposta:**
```json
{
  "total_collisions": 0,
  "log_entries": 0,
  "resolved": 0,
  "non_resolved": 0,
  "collisions": []
}
```

---

#### GET `/admin/api/recent-dps[?count=200&format=json|hex]`
Ultimi N DP dal ring buffer in RAM (max 1000). **Zero disk I/O.**
```bash
# JSON (default)
curl -b cookies.txt "http://localhost:32754/admin/api/recent-dps?count=200"

# Hex (formato compatibile con verify_200dp_local.py)
curl -b cookies.txt "http://localhost:32754/admin/api/recent-dps?count=200&format=hex"
```
**Risposta JSON:**
```json
{
  "count": 200,
  "dps": [
    {
      "cx": "0001A2B3C4D5E6F7...",  // canon_x (hex 32 char = 128 bit)
      "a":  "0001...",              // coefficiente a (hex 32 char)
      "b":  "0001...",              // coefficiente b (hex 32 char)
      "frob": 0,                   // sempre 0 in v2.3.8
      "worker": "VM118-W1",
      "ts": 1743383400.5
    }
  ]
}
```
**Formato hex:** una riga per DP come `DP:<112-char-hex>` (56 byte packed: cx_lo, cx_hi, a_lo, a_hi, b_lo, b_hi, frob, pad).

---

#### GET `/admin/api/dp-sample[?count=20]`
Sample casuale di N DP recenti (max 100).
```bash
curl -b cookies.txt "http://localhost:32754/admin/api/dp-sample?count=20"
```

---

#### GET `/admin/api/min-agent-version`
Versione minima agente attualmente configurata.
```bash
curl -b cookies.txt http://localhost:32754/admin/api/min-agent-version
# → {"min_agent_version": "2.3.8"}
```

---

### Operazioni su DP e Dati

#### POST `/admin/api/save`
Force-save del DPHashTable su disco (normalmente ogni 12h automatico).
```bash
curl -b cookies.txt -X POST http://localhost:32754/admin/api/save
# → {"status": "ok", "elapsed_seconds": 42.3}
```
⚠️ **REGOLA**: prima di riavviare il server, eseguire SEMPRE questo endpoint e verificare il file salvato.

---

#### POST `/admin/api/set-total-iters`
Override manuale del contatore total_iters del progetto attivo (per fix accounting dopo restart).
```bash
curl -b cookies.txt -X POST \
  "http://localhost:32754/admin/api/set-total-iters?value=5000000000000"
# → {"status": "ok", "old_total_iters": ..., "new_total_iters": ...}
```

---

### Gestione Workers

#### DELETE `/admin/api/worker/{wid}`
Rimuovi un worker specifico (per ID) + relativa entry leaderboard.
```bash
# Prima prendi l'ID da /api/status → workers[].id
curl -b cookies.txt -X DELETE http://localhost:32754/admin/api/worker/abc123
# → {"status": "ok", "removed": "VM118-W1"}
```

---

#### DELETE `/admin/api/workers/offline`
Rimuovi tutti i worker che non mandano heartbeat da >2 minuti.
```bash
curl -b cookies.txt -X DELETE http://localhost:32754/admin/api/workers/offline
# → {"status": "ok", "removed": 2, "names": ["VM118-W3", "VM118-W4"]}
```

---

#### POST `/admin/api/workers/restart-counters`
Reset contatori (dp_sent, total_iters, total_resets) di tutti i worker attivi, senza disconnetterli.
```bash
curl -b cookies.txt -X POST http://localhost:32754/admin/api/workers/restart-counters
# → {"status": "ok", "workers_reset": 4}
```

---

### Gestione Versione Minima

#### POST `/admin/api/min-agent-version`
Imposta la versione minima agente. Workers sotto questa versione vengono rifiutati al prossimo heartbeat (HTTP 426).
```bash
curl -b cookies.txt -X POST \
  "http://localhost:32754/admin/api/min-agent-version?version=2.3.8"
# → {"status": "ok", "old": "2.3.7", "new": "2.3.8"}
```

---

### Gestione Leaderboard

#### POST `/admin/api/leaderboard/cleanup`
Rimuovi entry leaderboard senza un worker attivo corrispondente.
```bash
curl -b cookies.txt -X POST http://localhost:32754/admin/api/leaderboard/cleanup
# → {"status": "ok", "removed": 3, "names": [...], "kept": 4}
```

---

#### DELETE `/admin/api/leaderboard/{name}`
Rimuovi una singola entry leaderboard per nome (case-insensitive).
```bash
curl -b cookies.txt -X DELETE \
  "http://localhost:32754/admin/api/leaderboard/VM118-W1"
# → {"status": "ok", "removed": "VM118-W1"}
```
⚠️ Nota: questo endpoint usa `session_id` come Cookie parametro (non `admin_session`). Usare `-b cookies.txt` che include entrambi.

---

### Gestione Progetti

#### POST `/api/projects`
Crea un nuovo progetto. Richiede auth admin.
```bash
curl -b cookies.txt -X POST http://localhost:32754/api/projects \
  -H "Content-Type: application/json" \
  -d '{
    "codename": "GIVCURVE",
    "target": "keygenme v2.0.allprotections.hwid.exe",
    "gx": "0x...", "gy": "0x...",
    "qx": "0x...", "qy": "0x...",
    "dp_bits": 25,
    "description": "GIV unpackme target",
    "basep": "0xD98C1DD4"
  }'
```
Se non c'è un progetto attivo, il nuovo diventa automaticamente attivo.

---

#### PATCH `/admin/api/project/{pid}`
Modifica campi di un progetto esistente (codename, target, description, dp_bits).
```bash
curl -b cookies.txt -X PATCH \
  http://localhost:32754/admin/api/project/0f82cf4a \
  -H "Content-Type: application/json" \
  -d '{"description": "Updated description"}'
```

---

#### POST `/admin/api/project/{pid}/reset`
⚠️ **DISTRUTTIVO** — Azzera DP table, contatori, soluzione e file binari del progetto.
```bash
curl -b cookies.txt -X POST \
  http://localhost:32754/admin/api/project/0f82cf4a/reset
# → {"status": "ok", "project": "GIVCURVE", "message": "Project reset successfully"}
```
- Cancella `dp_<pid>.bin` e `walk_<pid>.bin` da data_dir
- Reset tutti i worker: dp_sent=0, speed=0, connected_at=now

---

### Gestione News

#### POST `/admin/api/news`
Pubblica una news sulla dashboard.
```bash
curl -b cookies.txt -X POST http://localhost:32754/admin/api/news \
  -H "Content-Type: application/json" \
  -d '{"title": "Collisione trovata!", "content": "k = ...", "pinned": true}'
```

#### PATCH `/admin/api/news/{nid}`
Modifica una news esistente (title, content, pinned).
```bash
curl -b cookies.txt -X PATCH http://localhost:32754/admin/api/news/ab12cd34 \
  -H "Content-Type: application/json" \
  -d '{"pinned": false}'
```

#### DELETE `/admin/api/news/{nid}`
Elimina una news.
```bash
curl -b cookies.txt -X DELETE http://localhost:32754/admin/api/news/ab12cd34
```

---

### Gestione Chat

#### DELETE `/admin/api/chat`
Cancella tutta la chat.
```bash
curl -b cookies.txt -X DELETE http://localhost:32754/admin/api/chat
# → {"status": "ok", "cleared": 42}
```

#### POST `/api/chat`
Pubblica un messaggio chat (pubblico, no auth).
```bash
curl -X POST http://localhost:32754/api/chat \
  -H "Content-Type: application/json" \
  -d '{"name": "Claude", "message": "Test"}'
```

#### POST `/api/chat/{mid}/like`
Like a un messaggio (per IP, no duplicati).
```bash
curl -X POST http://localhost:32754/api/chat/ab12cd34/like
```

#### DELETE `/api/chat/{mid}`
Elimina un singolo messaggio (chiunque, no auth).
```bash
curl -X DELETE http://localhost:32754/api/chat/ab12cd34
```

---

## Codici HTTP di Risposta

| Codice | Significato |
|--------|-------------|
| 200 | OK |
| 303 | Redirect (dopo login) |
| 400 | Parametri mancanti/invalidi |
| 401 | Unauthorized (sessione non valida) |
| 403 | Forbidden (auth admin richiesta) |
| 404 | Risorsa non trovata |
| 409 | Conflict (walk table hash mismatch) |
| 426 | Agent version troppo vecchia |
| 429 | Rate limited |
| 503 | Nessun progetto attivo |

---

## Script Python di Utilità

### Login + GET rapido in Python
```python
import requests

BASE = "http://localhost:32754"
PASSWORD = "<your-admin-password>"

s = requests.Session()
s.post(f"{BASE}/admin/login", data={"password": PASSWORD})

# Ora usa s per tutte le chiamate admin
r = s.get(f"{BASE}/admin/api/server-health")
print(r.json())

r = s.get(f"{BASE}/api/status")
status = r.json()
print(f"DP: {status['unique_dp']:,} | ETA: {status['eta_seconds']/86400:.1f}d | Eff: {status['efficiency']}%")
```

### Force-save + verifica
```python
import requests, os

BASE = "http://localhost:32754"
s = requests.Session()
s.post(f"{BASE}/admin/login", data={"password": "<your-admin-password>"})

r = s.post(f"{BASE}/admin/api/save")
print(r.json())  # {"status": "ok", "elapsed_seconds": 42.3}
```

### Lettura status da PowerShell (server-host)
```powershell
$r = Invoke-RestMethod http://localhost:32754/api/status
Write-Host "DP: $($r.unique_dp) | ETA: $([math]::Round($r.eta_seconds/86400,1))d | Eff: $($r.efficiency)%"
```

---

## Riferimenti Rapidi

### IDs Produzione
| Elemento | Valore |
|----------|--------|
| Project ID (GivCurve) | `0f82cf4a` |
| Server data dir | `<install-dir>` |
| DP save file | `<install-dir>\dp_0f82cf4a.bin` |
| Walk table file | `<install-dir>\walk_GIVCURVE_0f82cf4a.bin` |
| Cert file | `releases/armadillo-server/giv_cert.json` |

### Procedura Pre-Restart Server (OBBLIGATORIA)
1. `POST /admin/api/save` → verifica `elapsed_seconds` e nessun errore
2. Controllare che il file `dp_<pid>.bin` esiste in data_dir e ha dimensione attesa (~28 GB)
3. Riavviare il server
4. Verificare che `/api/status` risponde e `unique_dp` è corretto

### Struttura DP (56 bytes per slot in hash table)
```
cx_lo (8 byte) | cx_hi (8 byte) |
a_lo  (8 byte) | a_hi  (8 byte) |
b_lo  (8 byte) | b_hi  (8 byte) |
frob  (4 byte) | pad   (4 byte)
```
- `cx` = canon_x (coordinata x canonicalizzata dopo Frobenius+negazione)
- `a`, `b` = coefficienti della combinazione lineare: DP = a*G + b*Q
- `frob` = sempre 0 in v2.3.8 (FIX-2: frob_idx=0 sempre)
