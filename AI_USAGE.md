# AI usage

Tools: Claude (claude.ai chat) generated the first draft of the repo; I ran, tested and edited it.

## Three places the AI was wrong or had to be checked
1. **Guessed column names.** The first training script hardcoded a target and id column name
   that were assumptions. Fix: target is now detected as the column present in dev but absent
   from test, with `TARGET_COL`/`ID_COL` overrides.
2. **Guessed database schema.** `db/schema.sql` uses column names from the problem statement,
   not from the real CSV. Fix: `scripts/load_db.py` prints every CSV column it could not map.
3. **Unverified pinned versions.** `requirements.txt` versions were chosen without checking my
   environment. Fix: verified the install and tests pass before submitting.
