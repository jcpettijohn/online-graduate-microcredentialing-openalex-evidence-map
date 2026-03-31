# Theme modeling report

Input: `outputs/core_analytic_set.csv` (2150 records)

Method: **nmf**

## Parameters

- n_themes: 12
- text_fields: title, abstract, keywords
- tfidf: max_features=6000, min_df=2, ngram_max=2
- seed: 42

## Candidate themes (auto-generated)

### Theme 10 (n=451)

Top terms: economics; students; skills; social; market; college; economic; career; work; workforce; programs; labour

### Theme 11 (n=316)

Top terms: engineering; ai; management; science; process; computer; intelligence; science engineering; ethics; knowledge; artificial; artificial intelligence

### Theme 2 (n=228)

Top terms: gamification; game; motivation; students; engagement; elements; gamified; student; psychology; study; design; games

### Theme 8 (n=211)

Top terms: learning; teaching; students; online; technology; education; online learning; lifelong; lifelong learning; design; educational; based

### Theme 1 (n=182)

Top terms: security; iot; internet; authentication; data; smart; things; network; privacy; internet things; cloud; computing

### Theme 4 (n=158)

Top terms: health; care; medicine; health care; nursing; mental; medical; mental health; public health; population; app; medical education

### Theme 9 (n=116)

Top terms: badges; digital; digital badges; open; open badges; badge; literacy; skills; badging; professional; information literacy; professional development

### Theme 0 (n=106)

Top terms: education; higher education; higher; political; institutions; political science; science; pedagogy; mathematics; university; universities; educational

### Theme 7 (n=104)

Top terms: online; moocs; open; mooc; course; open online; massive; massive open; courses; online course; online courses; courses moocs

### Theme 3 (n=95)

Top terms: micro; micro credentials; credentials; credential; micro credential; credentialing; lifelong; learners; lifelong learning; micro credentialing; development; institutions

### Theme 5 (n=92)

Top terms: blockchain; blockchain technology; technology; blockchain based; security; smart; computer security; applications; blockchain computer; computer; contract; distributed

### Theme 6 (n=91)

Top terms: covid; covid 19; 19; pandemic; coronavirus; 2019; disease; coronavirus disease; disease 2019; 2019 covid; online; 19 pandemic

## Outputs

- `outputs/theme_topics.csv`
- `outputs/theme_assignments.csv`
- `outputs/theme_coding_sheet.csv`
- `outputs/fig_theme_sizes.pdf`
