#!/bin/sh

# Usage: ./download_datasets.sh [--purge] [output_dir]
#   --purge      Remove all existing datasets before downloading
#   output_dir   Directory to download datasets into (default: ./raw_datasets)
#
# Every dataset is prepared in a work directory and moved into place only when
# complete, so a dataset that failed is downloaded again on the next run.
# Exits with status 1 and lists what is missing if anything failed.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "${SCRIPT_DIR}/scripts/download_lib.sh"

PURGE=false
OUTPUT_DIR=""

for arg in "$@"; do
    if [ "$arg" = "--purge" ]; then
        PURGE=true
    else
        OUTPUT_DIR="$arg"
    fi
done

OUTPUT_DIR="${OUTPUT_DIR:-./raw_datasets}"

if [ "$PURGE" = true ]; then
    echo "Purging all datasets in ${OUTPUT_DIR}..."
    rm -rf "$OUTPUT_DIR"
fi

start_downloads "$OUTPUT_DIR"

#### Files hosted at https://huggingface.co/datasets/steb-benchmark/steb-data

# hosted <path in repo> <sha256>
hosted() {
    python3 "${SCRIPT_DIR}/scripts/fetch_hosted_file.py" "$1" "$2"
}

# hosted_tar <path in repo> <sha256> <folder to extract into>
hosted_tar() {
    hosted "$1" "$2"
    tar -xzf "$1" -C "$3"
    rm "$1"
}

#### Datasets

# Note: The blog_authorship_corpus download is currently disabled due to an unreliable server.
# curl -k -O http://www.cs.biu.ac.il/~koppel/blogs/blogs.zip

install_dataset hate-speech-dataset \
    clone_github Vicomtech/hate-speech-dataset hate-speech-dataset

install_dataset hate-speech-and-offensive-language \
    clone_github t-davidson/hate-speech-and-offensive-language hate-speech-and-offensive-language

install_dataset CharCnn_Keras \
    clone_github mhjabreel/CharCnn_Keras CharCnn_Keras

get_enron_authorship_corpus() {
    fetch https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/f0527105-2774-423e-80ca-cc692b70b6cb enron.zip
    extract_zip enron.zip
    mv 'Enron (80 authors)' enron_authorship_corpus
}
install_dataset enron_authorship_corpus get_enron_authorship_corpus

# These two archives contain their own top-level folder, the others do not.
install_dataset jigsaw-toxic-comment-classification-challenge hosted_tar \
    jigsaw-toxic-comment-classification-challenge/jigsaw-toxic-comment-classification-challenge.tar.gz \
    195c33d02968db62eac7e72bbf00c77da99ea74d34e20ea8c89c1d6d261aca7e .
install_dataset gede_essay_detection hosted_tar \
    gede_essay_detection/gede_essay_detection.tar.gz \
    20cba9802226ddb82da710d5a14f63bdd14440060e314899e24ff5c4352a7d3a .

install_dataset fanfiction_retrieval hosted_tar \
    fanfiction_retrieval/fanfiction_retrieval.tar.gz \
    6257920845979aca266bb7f2124f6883537d39e6ba5bcf4ae9769859c79c030c fanfiction_retrieval
install_dataset amazon_retrieval hosted_tar \
    amazon_retrieval/amazon_retrieval.tar.gz \
    7bb002fd45b422f52a46d535e7522009de037e76adde5eeae4c633cf453fb850 amazon_retrieval
install_dataset stackexchange_retrieval hosted_tar \
    stackexchange_retrieval/stackexchange_retrieval.tar.gz \
    92822e8ce2a9e6fc4353b4e2f67f423f40619107882e13d020d4f5a596251326 stackexchange_retrieval
install_dataset radiotalk hosted_tar \
    radiotalk/radiotalk.tar.gz \
    0ab81baaa81f4806532410dffc8d0728a532bd0b59c75b8dba404d0559cf9146 radiotalk

# Graded Formality GPT-5-mini
get_graded_formality() {
    hosted graded_formality/graded_formality_generated_gpt-5-mini.zip \
        f0ac37727c8f3953b91211fc2859685d1cb11938d9763363a504d3ac254287b0
    cd graded_formality
    extract_zip graded_formality_generated_gpt-5-mini.zip
    rm -rf __MACOSX graded_formality_generated_gpt-5-mini.zip
}
install_dataset graded_formality get_graded_formality

# AuthBench, all 10 test-split languages. One run downloads the test split once
# and writes every language. Each language's config.json submetrics were
# generated once from this same frozen test split (see
# scripts/prepare_authbench.py --help), so only the raw JSONL files are
# written here, not the committed configs.
get_authbench() {
    python3 "${SCRIPT_DIR}/scripts/prepare_authbench.py" --all-langs --skip-config --raw-data-dir "$PWD"
}
AUTHBENCH_TARGETS=""
for lang in en ru zh ar de es ko fr ja hi; do
    AUTHBENCH_TARGETS="${AUTHBENCH_TARGETS} authbench_attribution_${lang}"
done
install_dataset "$AUTHBENCH_TARGETS" get_authbench

install_dataset STEL clone_github_folder nlpsoc/STEL STEL Data/STEL

# OneStopEnglishCorpus (Texts-SeparatedByReadingLevel)
install_dataset OneStopEnglishCorpus \
    clone_github nishkalavallabhi/OneStopEnglishCorpus OneStopEnglishCorpus

# PAN AV-15
get_pan15() {
    fetch https://zenodo.org/records/3737563/files/pan15-authorship-verification-test-and-training.zip pan15.zip
    extract_zip pan15.zip
    extract_zip pan15-authorship-verification-test-dataset2-2015-04-19.zip
    cd pan15-authorship-verification-test-dataset2-2015-04-19
    extract_zip "*.zip"
    rm *.zip
}
install_dataset pan15-authorship-verification-test-dataset2-2015-04-19 get_pan15

# PAN AV-14
get_pan14() {
    mkdir pan14-authorship-verification-test-2014-04-22
    cd pan14-authorship-verification-test-2014-04-22
    fetch https://zenodo.org/records/3716033/files/pan14-authorship-verification-test-and-training.zip pan14.zip
    extract_zip pan14.zip
    extract_zip pan14-authorship-verification-test-corpus1-2014-04-22.zip
    extract_zip pan14-authorship-verification-test-corpus2-2014-04-22.zip
    extract_zip "*test-corpus1*.zip"
    extract_zip "*test-corpus2*.zip"
    rm *.zip
}
install_dataset pan14-authorship-verification-test-2014-04-22 get_pan14

# PAN AV-13
get_pan13() {
    fetch https://zenodo.org/records/3715999/files/pan13-authorship-verification-test-and-training.zip pan13.zip
    extract_zip pan13.zip
    extract_zip pan13-authorship-verification-test-corpus2-2013-05-29.zip
}
install_dataset pan13-authorship-verification-test-corpus2-2013-05-29 get_pan13

# PAN AV-20 and AV-21, subsampled to 500 pairs. get_pan_av <folder>
get_pan_av() {
    fetch "https://zenodo.org/records/5106099/files/$1.zip" "$1.zip"
    extract_zip "$1.zip"
    echo "Subsampling $1 to 500 pairs..."
    python3 -I -c "
import json, random, sys

random.seed(42)
data_dir = sys.argv[1]

with open(f'{data_dir}/{data_dir}.jsonl') as f:
    data = [json.loads(line) for line in f]
with open(f'{data_dir}/{data_dir}-truth.jsonl') as f:
    truths = [json.loads(line) for line in f]

truth_by_id = {t['id']: t for t in truths}

same = [d for d in data if truth_by_id[d['id']]['same']]
diff = [d for d in data if not truth_by_id[d['id']]['same']]

random.shuffle(same)
random.shuffle(diff)
selected = same[:250] + diff[:250]

selected_ids = {d['id'] for d in selected}

with open(f'{data_dir}/{data_dir}.jsonl', 'w') as f:
    for d in selected:
        f.write(json.dumps(d) + '\n')
with open(f'{data_dir}/{data_dir}-truth.jsonl', 'w') as f:
    for t in truths:
        if t['id'] in selected_ids:
            f.write(json.dumps(t) + '\n')

print(f'  Kept {len(selected)} pairs (250 same, 250 different)')
" "$1"
}
install_dataset pan20-authorship-verification-test get_pan_av pan20-authorship-verification-test
install_dataset pan21-authorship-verification-test get_pan_av pan21-authorship-verification-test

# CORE Register Corpus
get_core() {
    mkdir CORE-corpus
    for split in train dev test; do
        fetch "https://github.com/TurkuNLP/CORE-corpus/raw/master/${split}.tsv.gz" "CORE-corpus/${split}.tsv.gz"
        gunzip "CORE-corpus/${split}.tsv.gz"
    done
}
install_dataset CORE-corpus get_core

# Machine Text Detection - M4
install_dataset M4 clone_github mbzuai-nlp/M4 M4
install_dataset DetectRL clone_github NLP2CT/DetectRL DetectRL

# PAN24 Generative Authorship (news)
get_pan24_news() {
    fetch https://zenodo.org/records/10718757/files/pan24-generative-authorship-news.zip pan24.zip
    extract_zip pan24.zip
}
install_dataset pan24-generative-authorship-news get_pan24_news

# PAN18 Style Change Detection — validation set only
get_pan18_style_change() {
    fetch https://zenodo.org/records/3746040/files/pan18-style-change-detection-validation-dataset-2018-01-31.zip pan18.zip
    extract_zip pan18.zip
    mv pan18-style-change-detection-validation-dataset-2018-01-31 pan18-style-change
}
install_dataset pan18-style-change get_pan18_style_change

# PAN22 Style Change Detection — three tasks, validation sets only
get_pan22_style_change() {
    fetch https://zenodo.org/records/6334245/files/pan22.zip pan22.zip
    extract_zip pan22.zip
    mkdir pan22-style-change
    mv dataset1/validation pan22-style-change/basic
    mv dataset2/validation pan22-style-change/advanced
    mv dataset3/validation pan22-style-change/sentence
}
install_dataset pan22-style-change get_pan22_style_change

# PAN23 Style Change Detection (multi-author writing style analysis) — validation sets only
get_pan23_style_change() {
    fetch https://zenodo.org/records/7729178/files/pan23-multi-author-analysis.zip pan23.zip
    extract_zip pan23.zip
    mkdir pan23-style-change
    prefix=pan23-multi-author-analysis-dataset
    mv "release/${prefix}1/${prefix}1-validation" pan23-style-change/easy
    mv "release/${prefix}2/${prefix}2-validation" pan23-style-change/medium
    mv "release/${prefix}3/${prefix}3-validation" pan23-style-change/hard
}
install_dataset pan23-style-change get_pan23_style_change

# PAN24, PAN25 and PAN26 Style Change Detection (multi-author writing style
# analysis) — validation sets only. get_style_change <url> <folder in zip> <target>
get_style_change() {
    fetch "$1" style-change.zip
    extract_zip style-change.zip
    mkdir "$3"
    for difficulty in easy medium hard; do
        mv "$2/${difficulty}/validation" "$3/${difficulty}"
    done
}
install_dataset pan24-style-change get_style_change \
    https://zenodo.org/records/10677876/files/pan24-multi-author-analysis.zip . pan24-style-change
install_dataset pan25-style-change get_style_change \
    https://zenodo.org/records/14891299/files/pan25-multi-author-analysis.zip . pan25-style-change
install_dataset pan26-style-change get_style_change \
    https://zenodo.org/records/19068843/files/mawsa26-pan-zenodo.zip mawsa26-pan-zenodo pan26-style-change

# PAN Generative AI Detection: one split of each. get_pan25_ai_detection <url> <split file> <target>
get_pan25_ai_detection() {
    fetch "$1" pan25.zip
    extract_zip -j pan25.zip "$2" -d "$3"
}
# Task 2 — dev set only
install_dataset pan25-generative-ai-detection-task2 get_pan25_ai_detection \
    https://zenodo.org/records/14966981/files/pan25-generative-ai-detection-task2-train.zip \
    dev.jsonl pan25-generative-ai-detection-task2
# Task 1 — validation set only
# (Same data is used in both the 2025 and 2026 editions of the shared task.)
install_dataset pan25-26-generative-ai-detection-task1 get_pan25_ai_detection \
    https://zenodo.org/records/14962653/files/pan25-generative-ai-detection-task1-train.zip \
    val.jsonl pan25-26-generative-ai-detection-task1

# PAN18 Cross-Domain Authorship Attribution
get_pan18_attribution() {
    fetch https://zenodo.org/records/3737849/files/pan18-cross-domain-authorship-attribution-dataset.zip pan18.zip
    extract_zip pan18.zip
    extract_zip pan18-cross-domain-authorship-attribution-test-dataset2-2018-04-20.zip

    echo "Converting PAN18 to retrieval JSONL format..."
    python3 -I -c "
import json, os

test_dir = 'pan18-cross-domain-authorship-attribution-test-dataset2-2018-04-20'
out_dir = 'pan18_cross_domain_authorship_attribution'
os.makedirs(out_dir, exist_ok=True)

with open(os.path.join(test_dir, 'collection-info.json')) as f:
    collection = json.load(f)

lang_problems = {}
for entry in collection:
    lang = entry['language']
    lang_problems.setdefault(lang, []).append(entry['problem-name'])

lang_names = {'en': 'english', 'fr': 'french', 'it': 'italian', 'pl': 'polish', 'sp': 'spanish'}

for lang, problems in sorted(lang_problems.items()):
    records = []
    for problem_name in problems:
        problem_dir = os.path.join(test_dir, problem_name)
        with open(os.path.join(problem_dir, 'ground-truth.json')) as f:
            gt = json.load(f)
        truth_map = {e['unknown-text']: e['true-author'] for e in gt['ground_truth']}

        # Candidate targets: concatenate known texts per author
        for candidate_dir in sorted(os.listdir(problem_dir)):
            candidate_path = os.path.join(problem_dir, candidate_dir)
            if not os.path.isdir(candidate_path) or candidate_dir == 'unknown':
                continue
            known_files = sorted(f for f in os.listdir(candidate_path) if f.endswith('.txt'))
            texts = []
            for kf in known_files:
                with open(os.path.join(candidate_path, kf), encoding='utf-8', errors='replace') as f:
                    texts.append(f.read())
            label = f'{problem_name}_{candidate_dir}'
            records.append({'text': '\n\n'.join(texts), 'label': label, 'is_query': False})

        # Unknown queries
        unknown_dir = os.path.join(problem_dir, 'unknown')
        for uf in sorted(os.listdir(unknown_dir)):
            if not uf.endswith('.txt'):
                continue
            with open(os.path.join(unknown_dir, uf), encoding='utf-8', errors='replace') as f:
                text = f.read()
            true_author = truth_map.get(uf)
            if true_author is None:
                continue
            label = f'{problem_name}_{true_author}'
            records.append({'text': text, 'label': label, 'is_query': True})

    lang_name = lang_names[lang]
    lang_dir = os.path.join(out_dir, lang_name)
    os.makedirs(lang_dir, exist_ok=True)
    out_file = os.path.join(lang_dir, f'pan18_{lang_name}.jsonl')
    with open(out_file, 'w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')
    n_queries = sum(1 for r in records if r['is_query'])
    n_targets = sum(1 for r in records if not r['is_query'])
    print(f'  {lang_name}: {n_targets} targets, {n_queries} queries')
"
}
install_dataset pan18_cross_domain_authorship_attribution get_pan18_attribution

# Groenwold et al. 2020 AAVE/SAE parallel tweets (EMNLP 2020)
get_twitter_aave_sae() {
    fetch https://aclanthology.org/attachments/2020.emnlp-main.473.OptionalSupplementaryMaterial.zip twitter.zip
    extract_zip -j twitter.zip "EMNLP-AAVE-files/aave_samples.txt" "EMNLP-AAVE-files/sae_samples.txt" -d twitter_aave_sae
}
install_dataset twitter_aave_sae get_twitter_aave_sae

# Xu et al. 2012 parallel Shakespeare (COLING 2012)
get_parallel_shakespeare() {
    clone_github_folder cocoxu/Shakespeare shakespeare_repo data/align/plays/merged
    mkdir parallel_shakespeare
    mv shakespeare_repo/data/align/plays/merged/*.snt.aligned parallel_shakespeare/
}
install_dataset parallel_shakespeare get_parallel_shakespeare

# 8 verse-aligned public-domain English Bible translations (KJV, ASV, YLT, DARBY, DRA, BBE, WEB, LEB).
install_dataset bible_versions \
    clone_github_folder keithecarlson/StyleTransferBibleData bible_versions Data/Bibles

# MASC 3.0.0 (Manually Annotated Sub-Corpus) — text genre source
get_masc() {
    fetch https://www.anc.org/MASC/download/MASC-3.0.0.zip masc.zip --insecure
    extract_zip masc.zip
}
install_dataset MASC-3.0.0 get_masc

# Stanford politeness corpora (Wikipedia + Stack Exchange).
# Zip URLs taken from convokit's official download config:
#   https://github.com/CornellNLP/ConvoKit/blob/master/download_config.json
# (Same URLs convokit.download() resolves at runtime; using curl avoids
#  pulling the full convokit package as a dependency.)
get_politeness_corpus() {
    fetch "https://zissou.infosci.cornell.edu/convokit/datasets/$1/$1.zip" "$1.zip"
    extract_zip "$1.zip"
}
install_dataset wikipedia-politeness-corpus get_politeness_corpus wikipedia-politeness-corpus
install_dataset stack-exchange-politeness-corpus get_politeness_corpus stack-exchange-politeness-corpus

# PASTEL (Kang et al., EMNLP 2019) — parallel persona-annotated stories.
# Only the v2 stories subtree (~31M, ~7.9k JSON files) is needed by the
# loader. We selectively extract just that subtree from data_v2.zip so
# we don't pay for unzipping and re-deleting v2/sentences (~155M,
# ~40k JSON files) — bulk deletion of small files is slow on synced
# filesystems like iCloud Drive.
get_pastel() {
    clone_github_folder dykang/PASTEL pastel_repo data
    mkdir PASTEL
    extract_zip pastel_repo/data/data_v2.zip "v2/stories/*" -d PASTEL/data
}
install_dataset PASTEL get_pastel

# FCE released dataset (Cambridge Learner Corpus, FCE subset). Used for L1
# (native-language) prediction. Only the dataset/ subfolder (the learner
# script XMLs) is extracted; outliers/, prompts/, README, license, and the
# examiner-scores file are skipped.
get_fce_l1() {
    fetch https://s3-eu-west-1.amazonaws.com/ilexir-website-media/fce-released-dataset.zip fce.zip
    extract_zip fce.zip 'fce-released-dataset/dataset/*' -d fce_l1
}
install_dataset fce_l1 get_fce_l1

# CEECES 1 + 2 (Corpus of Early English Correspondence Extension Samplers,
# University of Helsinki, VARIENG). 18th-century English letters labelled by
# 20-year period; used for historical period prediction (issue #94).
get_ceeces() {
    mkdir -p ceeces/CEECES1 ceeces/CEECES2
    fetch https://zenodo.org/records/6411789/files/CEECES1-metadata.txt ceeces/CEECES1/CEECES1-metadata.txt
    fetch https://zenodo.org/records/6411789/files/CEECES-1.zip CEECES-1.zip
    extract_zip CEECES-1.zip -d ceeces/CEECES1
    fetch https://zenodo.org/records/5887101/files/CEECES2-metadata.txt ceeces/CEECES2/CEECES2-metadata.txt
    fetch https://zenodo.org/records/5887101/files/CEECES-2.zip CEECES-2.zip
    extract_zip CEECES-2.zip -d ceeces/CEECES2
}
install_dataset ceeces get_ceeces

# StylePTB (Lyu et al., NAACL 2021) — fine-grained style-transfer pairs.
# Source: https://github.com/lvyiwei1/StylePTB
# We only need fulldata.h16 (the master file with all 21 transformations
# interleaved as <code>/<source>/<target> triplets) plus the LICENSE.
# Note: the text is PTB-tokenized (lowercased, contractions split as
# "n't", "wo", "'s") — this is intentional and preserved.
get_styleptb() {
    mkdir StylePTB
    fetch https://raw.githubusercontent.com/lvyiwei1/StylePTB/master/fulldata.h16 StylePTB/fulldata.h16
    fetch https://raw.githubusercontent.com/lvyiwei1/StylePTB/master/LICENSE StylePTB/LICENSE
}
install_dataset StylePTB get_styleptb

# eWAVE (Kortmann, Lunkenheimer & Ehret 2020) — electronic World Atlas of
# Varieties of English. CLDF release on Zenodo, CC-BY 3.0.
get_ewave() {
    fetch "https://zenodo.org/api/records/17433568/files/cldf-datasets/ewave-v3.0.1.zip/content" ewave.zip
    extract_zip ewave.zip
    mkdir -p eWAVE/cldf
    mv cldf-datasets-ewave-*/cldf/examples.csv cldf-datasets-ewave-*/cldf/languages.csv eWAVE/cldf/
    mv cldf-datasets-ewave-*/LICENSE eWAVE/
}
install_dataset eWAVE get_ewave

#### Probing

install_dataset probing/blog_small.jsonl hosted probing/blog_small.jsonl \
    6573987ff95235ee7cd6cec22b542183622e60700c09d0b27da0c947e345ae8c
install_dataset probing/blog.jsonl hosted probing/blog.jsonl \
    947288fcc973ddb0c4d0731104d6e7f0b8c06a06f4b5d7c2a908a95308f9f155
install_dataset probing/stackexchange.jsonl hosted probing/stackexchange.jsonl \
    eaa2f1db57b6c13768f5f73da0c5e34e46f8181d74a5efff53780a87f1750a04
install_dataset probing/reddit.jsonl hosted probing/reddit.jsonl \
    9cb3eb8da91442235dc2da8d92e918a6f4215a76907bad84d5fcf7df92b95042
install_dataset probing/amazon.jsonl hosted probing/amazon.jsonl \
    f160185e1f5554bb1e6d77d82166e8e59b9dde49ea4c53313808dcb3f0c29a5b

report_missing
