---
layout: archive
title: "First or Corresponding Author Publications"
permalink: /publications/
author_profile: true
---
\* indicates equal contributors/co-first authors; ‡ indicates equal senior contributors/co-corresponding authors

{% if author.googlescholar %}
  You can also find my articles on <u><a href="{{author.googlescholar}}">my Google Scholar profile</a>.</u>
{% endif %}

## Selected Publications

{% include selected-publications.html %}

## Other Publications

{% assign selected_publications = site.data.selected_publications %}
{% for post in site.publications reversed %}
  {% unless selected_publications contains post.permalink %}
    {% include archive-single.html %}
  {% endunless %}
{% endfor %}



