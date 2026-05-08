bioasq/
└── oaqa-bioasq-e77fbbb/
    ├── .gitignore
    ├── INTERNAL_INSTRUCTION.md
    ├── LICENSE.txt
    ├── README.md
    ├── input/
    │   └── one-question.json
    ├── pom.xml
    └── src/
        └── main/
            ├── java/
            │   └── edu/
            │       └── cmu/
            │           └── lti/
            │               └── oaqa/
            │                   ├── baseqa/
            │                   │   ├── CasSerializer.java
            │                   │   ├── abstract_query/
            │                   │   │   ├── BagOfTokenAbstractQueryGenerator.java
            │                   │   │   ├── ConceptAbstractQueryGenerator.java
            │                   │   │   ├── TokenConceptAbstractQueryGenerator.java
            │                   │   │   └── TokenSelectionAbstractQueryGenerator.java
            │                   │   ├── answer/
            │                   │   │   ├── CavUtil.java
            │                   │   │   ├── collective_score/
            │                   │   │   │   └── scorers/
            │                   │   │   │       ├── DistanceCollectiveAnswerScorer.java
            │                   │   │   │       ├── EditDistanceCollectiveAnswerScorer.java
            │                   │   │   │       ├── OriginalCollectiveAnswerScorer.java
            │                   │   │   │       ├── ShapeDistanceCollectiveAnswerScorer.java
            │                   │   │   │       └── TypeCoercionCollectiveAnswerScorer.java
            │                   │   │   ├── generate/
            │                   │   │   │   ├── CavGenerationManager.java
            │                   │   │   │   └── generators/
            │                   │   │   │       ├── CavCoveringConceptCavGenerator.java
            │                   │   │   │       ├── CavGenerator.java
            │                   │   │   │       ├── ChoiceCavGenerator.java
            │                   │   │   │       ├── ConceptCavGenerator.java
            │                   │   │   │       ├── CoveringPhraseCavGenerator.java
            │                   │   │   │       └── QuantityCavGenerator.java
            │                   │   │   ├── modify/
            │                   │   │   │   ├── AnswerModificationManager.java
            │                   │   │   │   ├── CavModificationManager.java
            │                   │   │   │   └── modifiers/
            │                   │   │   │       ├── AnswerModifier.java
            │                   │   │   │       ├── CavMerger.java
            │                   │   │   │       ├── CavModifier.java
            │                   │   │   │       └── ListAnswerPruner.java
            │                   │   │   ├── score/
            │                   │   │   │   ├── AnswerCandidateProvider.java
            │                   │   │   │   ├── SimpleAnswerScorer.java
            │                   │   │   │   └── scorers/
            │                   │   │   │       ├── AnswerTypeAnswerScorer.java
            │                   │   │   │       ├── AvgCoveredTokenCountAnswerScorer.java
            │                   │   │   │       ├── CaoCountAnswerScorer.java
            │                   │   │   │       ├── ConceptOverlappingCountAnswerScorer.java
            │                   │   │   │       ├── ConceptProximityAnswerScorer.java
            │                   │   │   │       ├── ConceptTypeAnswerScorer.java
            │                   │   │   │       ├── FocusAnswerScorer.java
            │                   │   │   │       ├── FocusOverlappingCountAnswerScorer.java
            │                   │   │   │       ├── FocusProximityAnswerScorer.java
            │                   │   │   │       ├── NameCountAnswerScorer.java
            │                   │   │   │       ├── ParseAnswerScorer.java
            │                   │   │   │       ├── ParseHeadProximityAnswerScorer.java
            │                   │   │   │       ├── StopwordCountAnswerScorer.java
            │                   │   │   │       ├── TokenOverlappingCountAnswerScorer.java
            │                   │   │   │       ├── TokenProximityAnswerScorer.java
            │                   │   │   │       └── TypeCoercionAnswerScorer.java
            │                   │   │   └── yesno/
            │                   │   │       ├── AllYesYesNoAnswerPredictor.java
            │                   │   │       ├── YesNoAnswerPredictor.java
            │                   │   │       ├── YesNoAnswerTrainer.java
            │                   │   │       └── scorers/
            │                   │   │           ├── AlternateAnswerYesNoScorer.java
            │                   │   │           ├── ConceptOverlapYesNoScorer.java
            │                   │   │           ├── ExpectedAnswerOverlapYesNoScorer.java
            │                   │   │           ├── NegationYesNoScorer.java
            │                   │   │           ├── SentimentYesNoScorer.java
            │                   │   │           ├── TokenOverlapYesNoScorer.java
            │                   │   │           └── YesNoScorer.java
            │                   │   ├── answer_type/
            │                   │   │   ├── AnswerTypeCVPredictLoader.java
            │                   │   │   ├── AnswerTypeClassifierPredictor.java
            │                   │   │   ├── AnswerTypeClassifierTrainer.java
            │                   │   │   ├── ConceptGSAnswerTypeLabeler.java
            │                   │   │   ├── ConceptSearchGSAnswerTypeLabeler.java
            │                   │   │   ├── GSAnswerTypeLabeler.java
            │                   │   │   └── QuestionAnswerTypes.java
            │                   │   ├── concept/
            │                   │   │   ├── rerank/
            │                   │   │   │   ├── ConceptSearchResultCandidateProvider.java
            │                   │   │   │   ├── LuceneInMemoryConceptReranker.java
            │                   │   │   │   ├── MatchingNameConceptReranker.java
            │                   │   │   │   ├── ScoreSummationConceptReranker.java
            │                   │   │   │   ├── WeightingSearchIdConceptReranker.java
            │                   │   │   │   └── scorers/
            │                   │   │   │       ├── LuceneConceptScorer.java
            │                   │   │   │       ├── MatchingNameConceptScorer.java
            │                   │   │   │       └── OriginalScoreConceptScorer.java
            │                   │   │   └── retrieval/
            │                   │   │       └── LuceneConceptRetrievalExecutor.java
            │                   │   ├── document/
            │                   │   │   ├── rerank/
            │                   │   │   │   ├── DocumentCandidateProvider.java
            │                   │   │   │   ├── LogRegDocumentReranker.java
            │                   │   │   │   └── scorers/
            │                   │   │   │       ├── LuceneDocumentScorer.java
            │                   │   │   │       └── OriginalScoreDocumentScorer.java
            │                   │   │   └── retrieval/
            │                   │   │       └── LuceneDocumentRetrievalExecutor.java
            │                   │   ├── evidence/
            │                   │   │   ├── PassageToViewCopier.java
            │                   │   │   ├── concept/
            │                   │   │   │   ├── ConceptMerger.java
            │                   │   │   │   ├── ConceptSearcher.java
            │                   │   │   │   └── PassageConceptRecognizer.java
            │                   │   │   └── parse/
            │                   │   │       └── PassageParser.java
            │                   │   ├── learning_base/
            │                   │   │   ├── AbstractCandidateProvider.java
            │                   │   │   ├── AbstractScorer.java
            │                   │   │   ├── CVPredictLoader.java
            │                   │   │   ├── CandidateProvider.java
            │                   │   │   ├── ClassifierPredictor.java
            │                   │   │   ├── ClassifierTrainer.java
            │                   │   │   └── Scorer.java
            │                   │   ├── passage/
            │                   │   │   ├── RetrievalUtil.java
            │                   │   │   ├── rerank/
            │                   │   │   │   ├── PassageCandidateProvider.java
            │                   │   │   │   └── scorers/
            │                   │   │   │       ├── LuceneInMemoryPassageScorer.java
            │                   │   │   │       ├── MetaInfoPassageScorer.java
            │                   │   │   │       └── OriginalScorePassageScorer.java
            │                   │   │   └── retrieval/
            │                   │   │       ├── DocumentToPassageConverter.java
            │                   │   │       ├── ImprovedLuceneInMemorySentenceRetrievalExecutor.java
            │                   │   │       └── LuceneInMemorySentenceRetrievalExecutor.java
            │                   │   ├── preprocess/
            │                   │   │   ├── ConceptCacheUtil.java
            │                   │   │   ├── PassageConceptCache.java
            │                   │   │   └── QuestionConceptCache.java
            │                   │   ├── providers/
            │                   │   │   ├── kb/
            │                   │   │   │   ├── ConceptProvider.java
            │                   │   │   │   ├── ConceptSearchProvider.java
            │                   │   │   │   ├── FrequentPhraseConceptProvider.java
            │                   │   │   │   ├── LingPipeNerConceptProvider.java
            │                   │   │   │   ├── OpenNlpChunkerConceptProvider.java
            │                   │   │   │   └── SynonymExpansionProvider.java
            │                   │   │   ├── ml/
            │                   │   │   │   └── classifiers/
            │                   │   │   │       ├── ClassifierProvider.java
            │                   │   │   │       ├── FeatureConstructorProvider.java
            │                   │   │   │       ├── FeatureConstructorProviderImpl.java
            │                   │   │   │       ├── LibLinearProvider.java
            │                   │   │   │       ├── LibSvmProvider.java
            │                   │   │   │       ├── MekaProvider.java
            │                   │   │   │       └── WekaProvider.java
            │                   │   │   ├── parser/
            │                   │   │   │   ├── ClearParserProvider.java
            │                   │   │   │   ├── LingPipeParserProvider.java
            │                   │   │   │   └── ParserProvider.java
            │                   │   │   └── query/
            │                   │   │       ├── BagOfPhraseQueryStringConstructor.java
            │                   │   │       ├── BooleanBagOfPhraseQueryStringConstructor.java
            │                   │   │       ├── LuceneQueryStringConstructor.java
            │                   │   │       └── QueryStringConstructor.java
            │                   │   └── question/
            │                   │       ├── concept/
            │                   │       │   └── QuestionConceptRecognizer.java
            │                   │       ├── focus/
            │                   │       │   └── QuestionFocusExtractor.java
            │                   │       ├── parse/
            │                   │       │   ├── QuestionLemmaDedowncaserDenormalizer.java
            │                   │       │   ├── QuestionParser.java
            │                   │       │   └── QuestionRegExProperNounTagger.java
            │                   │       └── yesno/
            │                   │           └── YesNoToFactoidQuestionConverter.java
            │                   ├── bioasq/
            │                   │   ├── concept/
            │                   │   │   ├── rerank/
            │                   │   │   │   └── scorers/
            │                   │   │   │       └── GoPubMedConceptRetrievalScorer.java
            │                   │   │   └── retrieval/
            │                   │   │       ├── GoPubMedConceptRetrievalExecutor.java
            │                   │   │       └── GoPubMedSeparateConceptRetrievalExecutor.java
            │                   │   ├── document/
            │                   │   │   └── retrieval/
            │                   │   │       ├── DiXuProprietaryDocumentRetrievalClient.java
            │                   │   │       └── GoPubMedDocumentRetrievalExecutor.java
            │                   │   ├── eval/
            │                   │   │   └── calculator/
            │                   │   │       ├── AnswerEvalCalculator.java
            │                   │   │       └── AnswerEvalMeasure.java
            │                   │   ├── passage/
            │                   │   │   └── PmcContentSetter.java
            │                   │   ├── triple/
            │                   │   │   └── retrieval/
            │                   │   │       └── GoPubMedTripleRetrievalExecutor.java
            │                   │   └── util/
            │                   │       └── BioASQUtil.java
            │                   └── bioqa/
            │                       └── providers/
            │                           ├── kb/
            │                           │   ├── CachedMetaMapConceptProvider.java
            │                           │   ├── CachedTmToolConceptProvider.java
            │                           │   ├── CachedUtsConceptSearchProvider.java
            │                           │   ├── CachedUtsSynonymExpansionProvider.java
            │                           │   ├── MetaMapConceptConvertUtil.java
            │                           │   ├── MetaMapConceptProvider.java
            │                           │   ├── MetaMapObject.java
            │                           │   ├── PubAnnotation.java
            │                           │   ├── PubAnnotationConvertUtil.java
            │                           │   ├── TmToolConceptProvider.java
            │                           │   ├── TmToolConceptProviderException.java
            │                           │   ├── UtsConceptSearchProvider.java
            │                           │   └── UtsSynonymExpansionProvider.java
            │                           └── query/
            │                               ├── PubMedQueryStringConstructor.java
            │                               └── PubMedQueryStringConstructorExample.java
            ├── resources/
            │   ├── baseqa/
            │   │   ├── abstract_query/
            │   │   │   ├── bag-of-token.yaml
            │   │   │   ├── concept-required.yaml
            │   │   │   ├── concept.yaml
            │   │   │   ├── token-concept.yaml
            │   │   │   ├── token-selection-pos-stoplist.yaml
            │   │   │   ├── token-selection-pos.yaml
            │   │   │   └── token-selection.yaml
            │   │   ├── answer/
            │   │   │   ├── collective_score/
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   └── scorers/
            │   │   │   │       ├── distance.yaml
            │   │   │   │       ├── edit-distance.yaml
            │   │   │   │       ├── original.yaml
            │   │   │   │       ├── shape-distance.yaml
            │   │   │   │       └── type-coercion.yaml
            │   │   │   ├── generate/
            │   │   │   │   ├── generate.yaml
            │   │   │   │   └── generators/
            │   │   │   │       ├── cav-covering-concept.yaml
            │   │   │   │       ├── choice.yaml
            │   │   │   │       ├── concept.yaml
            │   │   │   │       ├── covering-phrase.yaml
            │   │   │   │       └── quantity.yaml
            │   │   │   ├── modify/
            │   │   │   │   ├── modifiers/
            │   │   │   │   │   ├── list-50.yaml
            │   │   │   │   │   ├── list-70.yaml
            │   │   │   │   │   ├── merge.yaml
            │   │   │   │   │   ├── ratio-72.yaml
            │   │   │   │   │   └── ratio-88.yaml
            │   │   │   │   ├── modify.yaml
            │   │   │   │   └── pruner.yaml
            │   │   │   ├── score/
            │   │   │   │   ├── candidate-provider.yaml
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   ├── cv-load.yaml
            │   │   │   │   ├── scorers/
            │   │   │   │   │   ├── answer-type.yaml
            │   │   │   │   │   ├── avg-covered-token-count.yaml
            │   │   │   │   │   ├── cao-count.yaml
            │   │   │   │   │   ├── concept-overlap-count.yaml
            │   │   │   │   │   ├── concept-proximity.yaml
            │   │   │   │   │   ├── concept-type.yaml
            │   │   │   │   │   ├── focus-overlap-count.yaml
            │   │   │   │   │   ├── focus-proximity.yaml
            │   │   │   │   │   ├── focus.yaml
            │   │   │   │   │   ├── name-count.yaml
            │   │   │   │   │   ├── parse.yaml
            │   │   │   │   │   ├── parsehead-proximity.yaml
            │   │   │   │   │   ├── stopword-count.yaml
            │   │   │   │   │   ├── token-overlap-count.yaml
            │   │   │   │   │   ├── token-proximity.yaml
            │   │   │   │   │   └── type-coercion.yaml
            │   │   │   │   └── simple.yaml
            │   │   │   └── yesno/
            │   │   │       ├── all-yes.yaml
            │   │   │       ├── predict.yaml
            │   │   │       ├── scorers/
            │   │   │       │   ├── alternate-answer.yaml
            │   │   │       │   ├── concept-overlap.yaml
            │   │   │       │   ├── expected-answer-overlap.yaml
            │   │   │       │   ├── negation.yaml
            │   │   │       │   ├── sentiment.yaml
            │   │   │       │   └── token-overlap.yaml
            │   │   │       └── train.yaml
            │   │   ├── answer_type/
            │   │   │   ├── feature-constructor.yaml
            │   │   │   ├── gslabel-concept-search.yaml
            │   │   │   ├── gslabel-concept.yaml
            │   │   │   ├── load-cv.yaml
            │   │   │   ├── predict.yaml
            │   │   │   └── train.yaml
            │   │   ├── cas-serialize.yaml
            │   │   ├── concept/
            │   │   │   ├── rerank/
            │   │   │   │   ├── candidate-provider.yaml
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   ├── lucene.yaml
            │   │   │   │   ├── name-match.yaml
            │   │   │   │   ├── score-sum.yaml
            │   │   │   │   ├── scorers/
            │   │   │   │   │   ├── lucene.yaml
            │   │   │   │   │   ├── name-match.yaml
            │   │   │   │   │   └── original-score.yaml
            │   │   │   │   └── searchid-weight.yaml
            │   │   │   └── retrieval/
            │   │   │       └── lucene.yaml
            │   │   ├── document/
            │   │   │   ├── rerank/
            │   │   │   │   ├── candidate-provider.yaml
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   ├── cv-load.yaml
            │   │   │   │   ├── logreg.yaml
            │   │   │   │   └── scorers/
            │   │   │   │       ├── lucene.yaml
            │   │   │   │       └── original-score.yaml
            │   │   │   └── retrieval/
            │   │   │       └── lucene.yaml
            │   │   ├── evidence/
            │   │   │   ├── concept/
            │   │   │   │   ├── frequent-phrase.yaml
            │   │   │   │   ├── merge.yaml
            │   │   │   │   ├── opennlp-np.yaml
            │   │   │   │   ├── opennlp-npppnp.yaml
            │   │   │   │   └── search.yaml
            │   │   │   ├── parse/
            │   │   │   │   ├── clearnlp-general.yaml
            │   │   │   │   ├── lingpipe-indoeuro-brown.yaml
            │   │   │   │   └── lingpipe-regex-brown.yaml
            │   │   │   └── passage-to-view.yaml
            │   │   ├── learning_base/
            │   │   │   ├── classifier-predict.yaml
            │   │   │   ├── classifier-train.yaml
            │   │   │   └── cv-load.yaml
            │   │   ├── passage/
            │   │   │   ├── rerank/
            │   │   │   │   ├── candidate-provider.yaml
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   └── scorers/
            │   │   │   │       ├── lucene.yaml
            │   │   │   │       ├── meta-info.yaml
            │   │   │   │       └── original-score.yaml
            │   │   │   └── retrieval/
            │   │   │       ├── document-to-passage.yaml
            │   │   │       ├── lucene-sentence-improve.yaml
            │   │   │       └── lucene-sentence.yaml
            │   │   ├── preprocess/
            │   │   │   ├── passage-concept-cache.yaml
            │   │   │   └── question-concept-cache.yaml
            │   │   ├── providers/
            │   │   │   ├── kb/
            │   │   │   │   ├── frequent-phrase.yaml
            │   │   │   │   ├── opennlp-np.yaml
            │   │   │   │   ├── opennlp-npppnp.yaml
            │   │   │   │   └── opennlp.yaml
            │   │   │   ├── ml/
            │   │   │   │   └── classifiers/
            │   │   │   │       ├── feature-constructor.yaml
            │   │   │   │       ├── liblinear.yaml
            │   │   │   │       ├── libsvm.yaml
            │   │   │   │       ├── meka-pcc.yaml
            │   │   │   │       ├── meka.yaml
            │   │   │   │       ├── weka-cvr.yaml
            │   │   │   │       ├── weka-knn.yaml
            │   │   │   │       ├── weka-logistic.yaml
            │   │   │   │       ├── weka-reptree.yaml
            │   │   │   │       └── weka.yaml
            │   │   │   └── parser/
            │   │   │       ├── clearnlp-general.yaml
            │   │   │       ├── lingpipe-indoeuro-brown.yaml
            │   │   │       └── lingpipe-regex-brown.yaml
            │   │   └── question/
            │   │       ├── concept/
            │   │       │   ├── opennlp-np.yaml
            │   │       │   └── opennlp-npppnp.yaml
            │   │       ├── focus.yaml
            │   │       ├── parse/
            │   │       │   ├── clearnlp-general.yaml
            │   │       │   ├── lingpipe-indoeuro-brown.yaml
            │   │       │   └── lingpipe-regex-brown.yaml
            │   │       └── yesno/
            │   │           └── yesno-to-factoid.yaml
            │   ├── bioasq/
            │   │   ├── collection/
            │   │   │   └── json/
            │   │   │       └── json-cas-consumer.yaml
            │   │   ├── concept/
            │   │   │   ├── rerank/
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   ├── liblinear-predict.yaml
            │   │   │   │   ├── liblinear-train.yaml
            │   │   │   │   ├── liblinear.yaml
            │   │   │   │   ├── ontology-logreg-params.txt
            │   │   │   │   ├── scorers/
            │   │   │   │   │   └── gopubmed.yaml
            │   │   │   │   └── searchid-weight.yaml
            │   │   │   └── retrieval/
            │   │   │       ├── gopubmed-separate.yaml
            │   │   │       └── gopubmed.yaml
            │   │   ├── document/
            │   │   │   └── retrieval/
            │   │   │       ├── dixu-proprietary.yaml
            │   │   │       └── gopubmed.yaml
            │   │   ├── eval/
            │   │   │   └── calculator/
            │   │   │       └── answer-eval-calculator.yaml
            │   │   ├── gs/
            │   │   │   └── bioasq-qa-gs-decorator.yaml
            │   │   ├── passage/
            │   │   │   ├── pmc-content.yaml.template
            │   │   │   └── retrieval/
            │   │   │       └── document-to-passage.yaml
            │   │   ├── phase-a-evaluate.yaml
            │   │   ├── phase-a-test.yaml
            │   │   ├── phase-a-train-concept-document.yaml
            │   │   ├── phase-a-train-snippet.yaml
            │   │   ├── phase-b-evaluate-factoid-list.yaml
            │   │   ├── phase-b-evaluate-yesno.yaml
            │   │   ├── phase-b-test-factoid-list.yaml
            │   │   ├── phase-b-test-yesno.yaml
            │   │   ├── phase-b-train-answer-collective-score.yaml
            │   │   ├── phase-b-train-answer-score.yaml
            │   │   ├── phase-b-train-answer-type.yaml
            │   │   ├── phase-b-train-yesno.yaml
            │   │   ├── preprocess-answer-type-gslabel.yaml
            │   │   ├── preprocess-kb-cache.yaml
            │   │   ├── triple/
            │   │   │   └── retrieval/
            │   │   │       └── gopubmed.yaml
            │   │   └── yesno-evidence-alternate.yaml
            │   ├── bioqa/
            │   │   ├── abstract_query/
            │   │   │   └── token-concept.yaml
            │   │   ├── answer/
            │   │   │   ├── cao/
            │   │   │   │   ├── predict-crf.yaml
            │   │   │   │   ├── predict-hmm.yaml
            │   │   │   │   ├── train-crf.yaml
            │   │   │   │   ├── train-hmm.yaml
            │   │   │   │   ├── transducer-crf.yaml
            │   │   │   │   └── transducer-hmm.yaml
            │   │   │   ├── collective_score/
            │   │   │   │   ├── liblinear-predict.yaml
            │   │   │   │   ├── liblinear-train.yaml
            │   │   │   │   ├── liblinear.yaml
            │   │   │   │   ├── weka-cvr-predict.yaml
            │   │   │   │   ├── weka-cvr-train.yaml
            │   │   │   │   └── weka-cvr.yaml
            │   │   │   ├── generate/
            │   │   │   │   ├── generate.yaml
            │   │   │   │   └── generators/
            │   │   │   │       └── concept.yaml
            │   │   │   ├── score/
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   ├── cv-load-liblinear.yaml
            │   │   │   │   ├── liblinear-predict.yaml
            │   │   │   │   ├── liblinear-train.yaml
            │   │   │   │   ├── liblinear.yaml
            │   │   │   │   ├── scorers/
            │   │   │   │   │   ├── concept-proximity.yaml
            │   │   │   │   │   ├── parsehead-proximity.yaml
            │   │   │   │   │   ├── stopword-count.yaml
            │   │   │   │   │   └── token-proximity.yaml
            │   │   │   │   ├── weka-cvr-predict.yaml
            │   │   │   │   ├── weka-cvr-train.yaml
            │   │   │   │   └── weka-cvr.yaml
            │   │   │   └── yesno/
            │   │   │       ├── liblinear-predict.yaml
            │   │   │       ├── liblinear-train.yaml
            │   │   │       ├── liblinear.yaml
            │   │   │       ├── predict.yaml
            │   │   │       ├── scorers/
            │   │   │       │   ├── alternate-answer.yaml
            │   │   │       │   └── token-overlap.yaml
            │   │   │       ├── train.yaml
            │   │   │       ├── weka-cvr-predict.yaml
            │   │   │       ├── weka-cvr-train.yaml
            │   │   │       ├── weka-cvr.yaml
            │   │   │       ├── weka-logistic-predict.yaml
            │   │   │       ├── weka-logistic-train.yaml
            │   │   │       └── weka-logistic.yaml
            │   │   ├── answer_type/
            │   │   │   ├── gslabel-tmtool.yaml
            │   │   │   ├── gslabel-uts.yaml
            │   │   │   ├── liblinear-null-predict.yaml
            │   │   │   ├── liblinear-null-train.yaml
            │   │   │   ├── liblinear-null.yaml
            │   │   │   ├── liblinear-predict.yaml
            │   │   │   ├── liblinear-train.yaml
            │   │   │   ├── liblinear.yaml
            │   │   │   ├── load-cv-liblinear-null.yaml
            │   │   │   ├── load-cv-liblinear.yaml
            │   │   │   ├── meka-pcc-null-predict.yaml
            │   │   │   ├── meka-pcc-null-train.yaml
            │   │   │   ├── meka-pcc-null.yaml
            │   │   │   ├── meka-pcc-predict.yaml
            │   │   │   ├── meka-pcc-train.yaml
            │   │   │   ├── meka-pcc.yaml
            │   │   │   ├── weka-knn-null-predict.yaml
            │   │   │   ├── weka-knn-null-train.yaml
            │   │   │   ├── weka-knn-null.yaml
            │   │   │   ├── weka-knn-predict.yaml
            │   │   │   ├── weka-knn-train.yaml
            │   │   │   ├── weka-knn.yaml
            │   │   │   ├── weka-reptree-null-predict.yaml
            │   │   │   ├── weka-reptree-null-train.yaml
            │   │   │   ├── weka-reptree-null.yaml
            │   │   │   ├── weka-reptree-predict.yaml
            │   │   │   ├── weka-reptree-train.yaml
            │   │   │   └── weka-reptree.yaml
            │   │   ├── concept/
            │   │   │   ├── .gitignore
            │   │   │   ├── rerank/
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   ├── liblinear-predict.yaml
            │   │   │   │   ├── liblinear-train.yaml
            │   │   │   │   ├── liblinear.yaml
            │   │   │   │   ├── scorers/
            │   │   │   │   │   └── lucene-bioconcept.yaml.template
            │   │   │   │   ├── weka-logistic-predict.yaml
            │   │   │   │   ├── weka-logistic-train.yaml
            │   │   │   │   └── weka-logistic.yaml
            │   │   │   └── retrieval/
            │   │   │       └── lucene-bioconcept.yaml.template
            │   │   ├── document/
            │   │   │   ├── .gitignore
            │   │   │   ├── rerank/
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   ├── cv-load-liblinear.yaml
            │   │   │   │   ├── liblinear-predict.yaml
            │   │   │   │   ├── liblinear-train.yaml
            │   │   │   │   ├── liblinear.yaml
            │   │   │   │   ├── logreg-params.txt
            │   │   │   │   ├── logreg-pubmed.yaml
            │   │   │   │   ├── scorers/
            │   │   │   │   │   └── lucene-medline.yaml.template
            │   │   │   │   ├── weka-logistic-predict.yaml
            │   │   │   │   ├── weka-logistic-train.yaml
            │   │   │   │   └── weka-logistic.yaml
            │   │   │   └── retrieval/
            │   │   │       └── lucene-medline.yaml.template
            │   │   ├── evidence/
            │   │   │   ├── concept/
            │   │   │   │   ├── lingpipe-genetag.yaml
            │   │   │   │   ├── lingpipe-genia.yaml
            │   │   │   │   ├── metamap-cached.yaml
            │   │   │   │   ├── search-uts-cached.yaml
            │   │   │   │   ├── search-uts.yaml
            │   │   │   │   ├── tmtool-cached.yaml
            │   │   │   │   └── tmtool.yaml
            │   │   │   └── parse/
            │   │   │       ├── clearnlp-bioinformatics.yaml
            │   │   │       ├── clearnlp-medical.yaml
            │   │   │       ├── lingpipe-indoeuro-genia.yaml
            │   │   │       ├── lingpipe-indoeuro-medpost.yaml
            │   │   │       ├── lingpipe-regex-genia.yaml
            │   │   │       └── lingpipe-regex-medpost.yaml
            │   │   ├── passage/
            │   │   │   ├── rerank/
            │   │   │   │   ├── classifier-predict.yaml
            │   │   │   │   ├── classifier-train.yaml
            │   │   │   │   ├── liblinear-predict.yaml
            │   │   │   │   ├── liblinear-train.yaml
            │   │   │   │   ├── liblinear.yaml
            │   │   │   │   └── scorers/
            │   │   │   │       └── lucene.yaml
            │   │   │   └── retrieval/
            │   │   │       ├── lucene-sentence-medline-improve.yaml
            │   │   │       └── lucene-sentence-medline.yaml
            │   │   ├── preprocess/
            │   │   │   ├── passage-kb-cache.yaml
            │   │   │   └── question-kb-cache.yaml
            │   │   ├── providers/
            │   │   │   ├── kb/
            │   │   │   │   ├── .gitignore
            │   │   │   │   ├── concept-search-uts-cached.yaml.template
            │   │   │   │   ├── concept-search-uts.yaml.template
            │   │   │   │   ├── lingpipe-genetag.yaml
            │   │   │   │   ├── lingpipe-genia.yaml
            │   │   │   │   ├── metamap-cached.yaml.template
            │   │   │   │   ├── metamap.yaml.template
            │   │   │   │   ├── synonym-uts-cached.yaml.template
            │   │   │   │   ├── synonym-uts.yaml.template
            │   │   │   │   ├── tmtool-cached.yaml
            │   │   │   │   └── tmtool.yaml
            │   │   │   └── parser/
            │   │   │       ├── clearnlp-bioinformatics.yaml
            │   │   │       ├── clearnlp-medical.yaml
            │   │   │       ├── lingpipe-indoeuro-genia.yaml
            │   │   │       ├── lingpipe-indoeuro-medpost.yaml
            │   │   │       ├── lingpipe-regex-genia.yaml
            │   │   │       └── lingpipe-regex-medpost.yaml
            │   │   └── question/
            │   │       ├── concept/
            │   │       │   ├── lingpipe-genetag.yaml
            │   │       │   ├── lingpipe-genia.yaml
            │   │       │   ├── metamap-cached.yaml
            │   │       │   ├── metamap.yaml
            │   │       │   ├── tmtool-cached.yaml
            │   │       │   └── tmtool.yaml
            │   │       └── parse/
            │   │           ├── clearnlp-bioinformatics.yaml
            │   │           ├── clearnlp-medical.yaml
            │   │           ├── lingpipe-indoeuro-genia.yaml
            │   │           ├── lingpipe-indoeuro-medpost.yaml
            │   │           ├── lingpipe-regex-genia.yaml
            │   │           └── lingpipe-regex-medpost.yaml
            │   ├── dictionaries/
            │   │   ├── allowed-umls-types.txt
            │   │   ├── bioconcept-uri-prefix.tsv
            │   │   ├── negation-cues.txt
            │   │   ├── negative-words.txt
            │   │   ├── noun-tags.txt
            │   │   ├── pos-tags.txt
            │   │   ├── positive-words.txt
            │   │   ├── quantity-question-words.txt
            │   │   ├── stoplist-gene-modified.txt
            │   │   ├── stoplist-gene-top5k.txt
            │   │   ├── stoplist-gene.txt
            │   │   ├── stoplist-top5k.tsv
            │   │   ├── stoplist-top5k.txt
            │   │   └── stoplist.txt
            │   ├── log4j.properties
            │   ├── models/
            │   │   ├── bioasq/
            │   │   │   └── concept/
            │   │   │       └── rerank/
            │   │   │           ├── 4b-dev-liblinear.cv
            │   │   │           ├── 4b-dev-liblinear.findex
            │   │   │           ├── 4b-dev-liblinear.lindex
            │   │   │           └── 4b-dev-liblinear.model
            │   │   └── bioqa/
            │   │       ├── answer/
            │   │       │   ├── collective_score/
            │   │       │   │   ├── 4b-dev-liblinear.findex
            │   │       │   │   ├── 4b-dev-liblinear.lindex
            │   │       │   │   ├── 4b-dev-liblinear.model
            │   │       │   │   ├── 4b-dev-weka-cvr.dataset-schema
            │   │       │   │   └── 4b-dev-weka-cvr.model
            │   │       │   ├── score/
            │   │       │   │   ├── 4b-dev-liblinear.findex
            │   │       │   │   ├── 4b-dev-liblinear.lindex
            │   │       │   │   ├── 4b-dev-liblinear.model
            │   │       │   │   ├── 4b-dev-weka-cvr.dataset-schema
            │   │       │   │   └── 4b-dev-weka-cvr.model
            │   │       │   └── yesno/
            │   │       │       ├── 4b-dev-liblinear.findex
            │   │       │       ├── 4b-dev-liblinear.lindex
            │   │       │       ├── 4b-dev-liblinear.model
            │   │       │       ├── 4b-dev-weka-cvr.dataset-schema
            │   │       │       ├── 4b-dev-weka-cvr.model
            │   │       │       ├── 4b-dev-weka-logistic.dataset-schema
            │   │       │       ├── 4b-dev-weka-logistic.model
            │   │       │       ├── 4b-dev-weka-other.dataset-schema
            │   │       │       ├── 4b-dev-weka-other.model
            │   │       │       └── 4b-dev-weka.arff
            │   │       ├── answer_type/
            │   │       │   ├── 4b-dev-liblinear-null.findex
            │   │       │   ├── 4b-dev-liblinear-null.lindex
            │   │       │   ├── 4b-dev-liblinear-null.model
            │   │       │   ├── 4b-dev-liblinear.findex
            │   │       │   ├── 4b-dev-liblinear.lindex
            │   │       │   └── 4b-dev-liblinear.model
            │   │       ├── concept/
            │   │       │   └── rerank/
            │   │       │       ├── 4b-dev-liblinear.findex
            │   │       │       ├── 4b-dev-liblinear.lindex
            │   │       │       ├── 4b-dev-liblinear.model
            │   │       │       ├── 4b-dev-weka-logistic.dataset-schema
            │   │       │       ├── 4b-dev-weka-logistic.model
            │   │       │       └── 4b-dev-weka.arff
            │   │       ├── document/
            │   │       │   └── rerank/
            │   │       │       ├── 4b-dev-liblinear.findex
            │   │       │       ├── 4b-dev-liblinear.lindex
            │   │       │       ├── 4b-dev-liblinear.model
            │   │       │       ├── 4b-dev-weka-logistic.dataset-schema
            │   │       │       ├── 4b-dev-weka-logistic.model
            │   │       │       └── 4b-dev-weka.arff
            │   │       └── passage/
            │   │           └── rerank/
            │   │               ├── 4b-dev-liblinear.findex
            │   │               ├── 4b-dev-liblinear.lindex
            │   │               └── 4b-dev-liblinear.model
            │   └── properties/
            │       ├── direct-gopubmed-concept.properties
            │       ├── direct-gopubmed-concept.properties.old
            │       ├── direct-gopubmed-document.properties
            │       ├── direct-gopubmed-document.properties.old
            │       └── direct-gopubmed-triple.properties
            └── script/
                └── bioasq-dev-fixer.py