# Data, models, and methodological references

This source package contains project code, derived numerical score tables, and
split indices. It does not redistribute pretrained weights, audio, or BOLD files.
External resources retain their own terms and licenses.

## Data and features

- **Narratives:** Nastase et al. (2021), *The “Narratives” fMRI dataset for
  evaluating models of naturalistic language comprehension*. Scientific Data 8,
  250. https://doi.org/10.1038/s41597-021-01033-3  
  Dataset: https://openneuro.org/datasets/ds002345  
  Recorded dataset DOI: https://doi.org/10.18112/openneuro.ds002345.v1.1.4  
  The dataset description declares CC0. Alignment and derivatives are retrieved
  through the original DataLad dataset.
- **fMRIPrep:** Esteban et al. (2019), Nature Methods 16, 111–116.
  https://doi.org/10.1038/s41592-018-0235-4
- **Harvard–Oxford atlas:** accessed through Nilearn:
  https://nilearn.github.io/stable/modules/generated/nilearn.datasets.fetch_atlas_harvard_oxford.html
- **GloVe:** Pennington et al. (2014), EMNLP, 1532–1543.
  https://doi.org/10.3115/v1/D14-1162 · https://nlp.stanford.edu/projects/glove/
- **GPT-2:** Radford et al. (2019), *Language Models are Unsupervised Multitask
  Learners*. https://github.com/openai/gpt-2  
  Exact checkpoint: https://huggingface.co/openai-community/gpt2
- **Qwen3:** Yang et al. (2025), *Qwen3 Technical Report*.
  https://doi.org/10.48550/arXiv.2505.09388  
  Exact base checkpoint: https://huggingface.co/Qwen/Qwen3-1.7B-Base
- **wordfreq:** Speer (2022), *rspeer/wordfreq: v3.0* (v3.0.2),
  the author's recommended archival citation:
  https://doi.org/10.5281/zenodo.7199437  
  The experiment used installed software version **3.1.1**.
- **spaCy English pipeline:** https://spacy.io/models/en  
  Recorded versions: spaCy 3.8.18, en_core_web_sm 3.8.0.

## Scientific context

- Jain and Huth (2018), *Incorporating Context into Language Encoding Models for
  fMRI*. https://proceedings.neurips.cc/paper_files/paper/2018/hash/f471223d1a1614b58a7dc45c9d01df19-Abstract.html
- Kauf et al. (2024), *Lexical-Semantic Content, Not Syntactic Structure, Is the
  Main Contributor to ANN-Brain Similarity of fMRI Responses in the Language
  Network*. https://doi.org/10.1162/nol_a_00116
- Hadidi et al. (2026), *Spurious alignment between large language models and
  brains can emerge from non-robust methods and overlooked confounds*.
  https://doi.org/10.1038/s41467-026-72253-7
- Dupré la Tour et al. (2022), *Feature-space selection with banded ridge
  regression*. https://doi.org/10.1016/j.neuroimage.2022.119728
- Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*.
  https://www.jstor.org/stable/4615733
- Tikochinski et al. (2025), *Incremental accumulation of linguistic context in
  artificial and biological neural networks*.
  https://doi.org/10.1038/s41467-025-56162-9  
  Methodological reference repository:
  https://github.com/RefaelTikochinski/Incremental-Accumulation-of-Linguistic-Context-in-Artificial-and-Biological-Neural-Networks  
  Recorded commit: `4e1698259d7777d8d5f45577673f59b6881687cb`.
  Its files are not vendored or claimed as project-authored code.

## Implementation libraries

NumPy, pandas, SciPy, scikit-learn, Matplotlib, NiBabel, Nilearn, PyTorch,
Transformers, Hugging Face Hub, DataLad, and git-annex provide numerical,
neuroimaging, model-execution, and data-management infrastructure.
The requirements files record the direct Python dependencies. Project-authored
code handles feature assembly, splits, grouped-ridge search, interventions,
frozen evaluation, and statistical contrasts.

OpenAI Codex (https://openai.com/codex/) assisted with implementation, debugging,
and code documentation. No external repository is included as an unexplained
dependency or embedded Git checkout.
