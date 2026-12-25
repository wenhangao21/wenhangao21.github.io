---
permalink: /
title: "About me"
excerpt: "About me"
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

# About me

Ph.D. in Applied Math from Stony Brook; Research Scientist at Meta Recommendation Systems

GenAI, LLM4Rec

The best way to contact me is through email: wenhan(dot)gao(at symbol)stonybrook(dot)edu 📫  

<!--
- **Researcher**: 
	- Ph.D. Applied Mathematics from Stony Brook supervised by [Dr. Yi Liu](https://jacoblau0513.github.io/)
	- Generative Models, Large Language Models, AI for Science
- **Educator**:
	- AMS 326, Numerical Analysis (Upper level core course for undergrad students in Applied Math) 
		- Syllabus: [Link](https://wenhangao21.github.io/files/AMS326_teaching/AMS_326_Syllabus.pdf); Lecture Notes: [Link](https://github.com/wenhangao21/wenhangao21.github.io/tree/master/files/AMS326_teaching)
	- AMS 595, Fundamentals of Computing (Required course for most M.S. students in Applied Math) 
		- Syllabus: [Link](https://wenhangao21.github.io/files/AMS595_teaching/595_Syllabus_Fall2023.pdf); Lecture Notes: [Link](https://github.com/wenhangao21/wenhangao21.github.io/tree/master/files/AMS595_teaching)
		- Excellence in Teaching Award
	- [Technical Blogs](https://wenhangao21.github.io/tech_blogs/)
	
- **Engineer/Developer:**
	- [AI Paper Finder](https://github.com/wenhangao21/ICLR26_Paper_Finder) (15,000+ queries; 240+ GitHub stars; 2,000+ likes and saves on RedNote; 13,500+ members reached on LinkedIn)
	- [Technical Blogs with Code](https://wenhangao21.github.io/tech_blogs/)
	- Database and web hosting with LLM-based semantic search for [Neural PDE Solvers](https://github.com/bitzhangcy/Neural-PDE-Solver); In preparation; Seeking collaborators to help with data acquisition
-->


<!--
# News
* October 2025: Launched [AI Paper Finder](https://github.com/wenhangao21/ICLR26_Paper_Finder), a tool that helps researchers discover relevant literature in selected venues and years, powered by large language models. 
* October 2025: Gave a talk at the Institute for Advanced Computational Science (IACS-Stony Brook) on AI for Science. [Abstract](https://calendar.stonybrook.edu/site/iacs/event/iacs-student-seminar-speaker-wenhan-gao-applied-mathematics--statistics/);[Slides](https://wenhangao21.github.io/files/Wenhan_IACS_Student_Seminar_102025.pdf)
* May 2025: Co-first author on a paper accepted by ICML 2025 on 3D GNN explanation (XAI)!
* April 2025: First author on a paper accepted by TMLR on [expressive neural operators](https://openreview.net/forum?id=B0E2yjrNb8)!
* January 2025: First author on a paper accepted by ICLR 2025 on [discretization mismatch errors in neural operators](https://openreview.net/forum?id=J9FgrqOOni). 
* December 2024: Accepted an offer from [Visa Research](https://usa.visa.com/about-visa/visa-research.html) to work as an intern staff research scientist over the summer.
* November 2024: Passed the preliminary exam in AMS. [Slides](https://wenhangao21.github.io/files/Wenhan_Prelim_Public.pdf)
* October 2024: Received the NeurIPS Scholar Award, see you in Vancouver.
* September 2024: Co-first author on a paper, in collaboration with FSU, accepted by NeurIPS on [symmetries for molecular GNN active learning](https://www.cs.fsu.edu/dr-shayok-chakraborty-has-a-paper-accepted-at-neurips-2024/)!
* September 2024: First author on a paper accepted by TMLR on [symmetries in neural operators](https://openreview.net/forum?id=pMD7A77k3i)!
* August 2024: Finished teaching AMS 326, Numerical Analysis. Congrats to all my students on a job well done! [Syllabus](https://wenhangao21.github.io/files/AMS326_teaching/AMS_326_Syllabus.pdf);[Lecture Notes](https://github.com/wenhangao21/wenhangao21.github.io/tree/master/files/AMS326_teaching)
* August 2024: Mentored undergraduate student Xiang Liu (freshman in CS/AMS), who successfully completed a summer research project on neural operators for climate change through the SUNY SOAR program. Congrats!
* March 2024: Awarded the Excellence in Student Teaching Award from the AMS department at Stony Brook for Fall 2023!
* August 2023: Passed Ph.D. qualifying exam in AMS!
* February 2023: First author on a paper on [active learning-based sampling for high-dimensional PDEs](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=te4HWo0AAAAJ&citation_for_view=te4HWo0AAAAJ:u5HHmVD_uO8C) published in the Journal of Computational Physics.
-->

# Selected Publications

\* indicates equal contributors/co-first authors; ‡ indicates equal senior contributors/co-corresponding authors

{% assign selected_ids = "2026-12-17-CRISP, 2026-12-16-WSDM_LLM_Native_Retrieval, 2026-04-30-ICML_StP, 2025-05-01-ICML_RISE, 2025-01-22-ICLR25_CROP, 2021-12-26-error_sampling" | split: ", " %}
{% for id in selected_ids %}
  {% assign plink = "/publication/" | append: id %}
  {% assign matches = site.publications | where: "permalink", plink %}
  {% for post in matches %}
    {% include archive-single.html %}
  {% endfor %}
{% endfor %}

