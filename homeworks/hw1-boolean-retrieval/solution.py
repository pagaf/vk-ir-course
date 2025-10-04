#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Boolean retrieval homework solution"""

import argparse
import csv
import gzip
import json
import os
import re
import struct
from timeit import default_timer as timer
from collections import defaultdict
from nltk import tokenize

def preprocess(text):
    # Tokenize
    tokenizer = tokenize.RegexpTokenizer(r'\w+')
    tokens = tokenizer.tokenize(text if isinstance(text, str) else ("" if text is None else str(text)))
    # Normalize
    return [token.lower() for token in tokens]

def main():
    # Парсим опции командной строки
    parser = argparse.ArgumentParser(description='Indexing homework solution')
    parser.add_argument('--submission_file', help='output Kaggle submission file')
    parser.add_argument('--build_index', action='store_true', help='force reindexing')
    parser.add_argument('--index_dir', required=True, help='index directory')
    parser.add_argument('data_dir', help='input data directory')
    args = parser.parse_args()

    # Будем измерять время работы скрипта
    start = timer()

    docs_path = os.path.join(args.data_dir, 'vkmarco-docs.tsv')
    queries_path = os.path.join(args.data_dir, 'vkmarco-doceval-queries.tsv')
    objects_path = os.path.join(args.data_dir, 'objects.csv')

    if args.build_index:
        # Тут вы должны:
        # - загрузить тексты документов из файла args.data_dir/vkmarco-docs.tsv
        # - проиндексировать эти тексты, причем для разбиения текстов на слова (термины) надо воспользоваться функцией preprocess()
        # - сохранить получивший обратный индекс в папку переданную через параметр args.index_dir

        os.makedirs(args.index_dir, exist_ok=True)
        docid_to_int = {}
        postings = defaultdict(set)
        doc_count = 0

        with open(docs_path, 'r', encoding='utf-8', newline='') as f:
            reader = csv.reader(f, delimiter='\t')
            for row in reader:
                if not row or len(row) < 4:
                    continue
                doc_id = row[0]
                title = row[2]
                body = row[3]
                if doc_id not in docid_to_int:
                    docid_to_int[doc_id] = doc_count
                    doc_count += 1
                did = docid_to_int[doc_id]
                tokens = set(preprocess(title)) | set(preprocess(body))
                for t in tokens:
                    postings[t].add(did)

        vocab = {}
        bin_path = os.path.join(args.index_dir, "postings.bin")
        bout = open(bin_path, "wb")
        offset = 0
        pack_u32 = struct.Struct("<I").pack
        for term in sorted(postings.keys()):
            ids_sorted = sorted(postings[term])
            for did in ids_sorted:
                bout.write(pack_u32(did))
            vocab[term] = (offset, len(ids_sorted))
            offset += len(ids_sorted)
        bout.close()

        with gzip.open(os.path.join(args.index_dir, "vocab.json.gz"), "wt", encoding="utf-8") as g:
            json.dump(vocab, g, ensure_ascii=False)
        with gzip.open(os.path.join(args.index_dir, "docid_to_int.json.gz"), "wt", encoding="utf-8") as g:
            json.dump(docid_to_int, g, ensure_ascii=False)

    else:
        # Тут вы должны:
        # - загрузить поисковые запросы из файла args.data_dir/vkmarco-doceval-queries.tsv
        # - прогнать запросы через индекс и, для каждого запроса, найти все документы, в которых есть все слова (термины) из запроса.
        # - для разбиения текстов запросов на слова тоже используем функцию preprocess()
        # - сформировать ваш сабмишн, в котором для каждого объекта (пары запрос-документ) будет проставлена метка 1 (в документе есть все слова из запроса) или 0
        #
        # Для формирования сабмишна надо загрузить и использовать файлы args.data_dir/sample_submission.csv и args.data_dir/objects.csv

        vocab = json.load(gzip.open(os.path.join(args.index_dir, "vocab.json.gz"), "rt", encoding="utf-8"))
        docid_to_int = json.load(gzip.open(os.path.join(args.index_dir, "docid_to_int.json.gz"), "rt", encoding="utf-8"))

        post_path = os.path.join(args.index_dir, "postings.bin")
        fbin = open(post_path, "rb")
        mm = fbin.read()
        u32 = struct.Struct("<I")

        def postings_iter(term):
            meta = vocab.get(term)
            if not meta:
                return []
            start, length = meta
            byte_off = start * 4
            docs = []
            i = 0
            while i < length:
                did = u32.unpack_from(mm, byte_off + i * 4)[0]
                docs.append(did)
                i += 1
            return docs

        qid_to_terms = {}
        with open(queries_path, 'r', encoding='utf-8', newline='') as f:
            reader = csv.reader(f, delimiter='\t')
            for row in reader:
                if not row or len(row) < 2:
                    continue
                qid_to_terms[row[0]] = preprocess(row[1])

        q_cache = {}
        with open(args.submission_file, 'w', encoding='utf-8', newline='') as fout:
            writer = csv.writer(fout)
            writer.writerow(['ObjectId', 'Label'])
            with open(objects_path, 'r', encoding='utf-8', newline='') as fin:
                reader = csv.reader(fin)
                for row in reader:
                    if not row or len(row) < 3:
                        continue
                    oid, qid, did = row
                    if qid not in q_cache:
                        terms = qid_to_terms.get(qid, [])
                        if len(terms) == 0:
                            q_cache[qid] = set()
                        else:
                            lists = []
                            all_found = True
                            for t in terms:
                                lst = postings_iter(t)
                                if not lst:
                                    all_found = False
                                    break
                                lists.append(lst)
                            if not all_found:
                                q_cache[qid] = set()
                            else:
                                lists.sort(key=len)
                                res = set(lists[0])
                                for lst in lists[1:]:
                                    res &= set(lst)
                                q_cache[qid] = res
                    did_int = docid_to_int.get(did)
                    label = 1 if (did_int is not None and did_int in q_cache[qid]) else 0
                    writer.writerow([oid, label])
        fbin.close()

    # Репортим время работы скрипта
    elapsed = timer() - start
    print(f"finished, elapsed = {elapsed:.3f}")

if __name__ == "__main__":
    main()
