# Publishing the code (GitHub + Zenodo DOI)

Nothing has been uploaded. These are the steps for you to do, because they need your accounts.

1. **Choose a licence for the code.** For example, MIT allows reuse with credit. The datasets keep their own licences (CC BY 4.0, CC BY-SA 4.0 and CC BY-NC-SA 4.0 for voraus-AD) and are **not** redistributed; `.gitignore` excludes them. Add a `LICENSE` file with your choice.
2. **Fill in `CITATION.cff`:** your name, college and department.
3. **Create a GitHub repository** (public), then run from the project folder:
   ```powershell
   cd "D:\robot+execution+failures (2)"
   git init
   git add .
   git commit -m "Robot failure diagnosis: leakage-aware evaluation (Phase 11)"
   git branch -M main
   git remote add origin https://github.com/<your-user>/<repo-name>.git
   git push -u origin main
   ```
   Check the size before pushing: `.gitignore` leaves out the about 33 GB of data, but keeps the frozen models (about 21 MB) and the dashboard demo data (about 9 MB).
4. **Get a DOI:** sign in to zenodo.org with GitHub, enable the repository under *GitHub*, then create a GitHub *Release* (tag `v11.0`). Zenodo archives it and gives you a DOI. Add the DOI to `CITATION.cff` and the report.
5. **Submit the paper** (`reports/phase11_paper_draft.md`) to a student conference or workshop. Convert it to the venue's template (usually IEEE two-column LaTeX or Word), add author details, and keep Figures 15–17 plus one table of baseline results.
