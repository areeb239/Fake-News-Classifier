# IBM PBEL submission status

The public PBEL program information found so far does not establish the required files, deadline, repository visibility, hosting rules or submission procedure for this student's cohort. A college circular for a different cohort is not sufficient evidence for these requirements. The student's own email, portal instructions or mentor instructions are needed.

## Verified project status

- Local project: created from scratch, trained, tested, and committed locally.
- Model: the deployed Passive Aggressive pipeline remains unchanged. In the second study, it scored 73.4% accuracy and 0.728 macro F1 on 184 independent articles. The staged Linear SVM scored 67.4% and 0.672, so it was not promoted. Neither model is a reliable fact checker.
- Notebook: the second full-data workflow executed all 12 code cells without errors. The older Decision Tree and Passive Aggressive results remain documented as historical baselines.
- Tests: nine local tests passed, including direct Python versus FastAPI predictions for the staged model. The frontend JavaScript syntax check passed. The latest GitHub Actions run and public deployment still need verification after publishing this revision.
- Report: a measured PDF review draft and editable Markdown source were generated from `results/robustness_metrics.json`. Institution-specific formatting remains unverified.
- Website screenshots: captured during local browser testing; they are not yet packaged as image files.
- Original ISOT dataset: acquired from the University of Victoria research lab for local training; raw articles excluded from repository.
- Public GitHub repository: the reliability revision was published with the student's approval at https://github.com/areeb239/Fake-News-Classifier; GitHub Actions passed.
- Netlify deployment: the prior public website is live at https://newslens-fake-news.netlify.app; this revision's independent evaluation panel is pending deployment.
- Render deployment: the prior public API is live at https://newslens-fake-news-api.onrender.com; this revision's metrics file is pending deployment. The prediction model will remain the prior Passive Aggressive artifact.
- Official internship submission: pending verified instructions and user approval.

## Information needed before submission

1. The official email, portal page, PDF or screenshot stating this cohort's deadline and submission fields.
2. Author name, institution, department, cohort and mentor details that the student wants shown.
3. Whether the program requires a PDF report, slides, demonstration video, certificate or screenshots.
4. Whether a public repository and separate Netlify/Render hosting are accepted.

No certificate, internship submission confirmation or institutional endorsement is claimed.
