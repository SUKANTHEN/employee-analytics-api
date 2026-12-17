1. Step 1: Candidate phrase validation
   - Remove remaining non-skill phrases.
   - Identify meaningful skill-related noun phrases.
   - Group duplicates and linguistic variations.
   - Retain 3, 4 and 5-word candidates.
   Output: Clean compound skill candidate list.
2. Step 2: Decompose into individual sub-skills
   - Break each compound phrase into constituent words and sub-phrases.
   - Identify individual components.
   - Map components against EMSI canonical skills.
   Output: Compound-to-component mapping.
3. Step 3: Co-occurrence analysis
   - Calculate sub-skill co-occurrence.
   - Generate co-occurrence matrices.
   - Calculate Jaccard similarity, PMI and Lift.
   - Determine whether components frequently appear together.
   Output: Sub-skill association analysis.
4. Step 4: Disjointness and redundancy analysis
   - Determine whether constituent skills represent distinct competencies.
   - Identify overlapping concepts.
   - Check whether existing canonical skills already represent the compound concept.
   Output: Distinct vs overlapping skill components.
5. Step 5: Temporal analysis
   - Calculate monthly compound phrase frequency using job posting dates.
   - Analyse consistency and growth.
   - Identify temporary versus persistent skill expressions.
   Output: Monthly frequency and trend analysis.
6. Step 6: Taxonomy coverage assessment
   
   Compare candidates against EMSI using:
   - Exact matching.
   - Lexical matching.
   - Semantic similarity.
   - Component-level canonical mapping.
   Output: Taxonomy coverage gap report.
7. Step 7: Statistical validation
   - Formulate null and alternative hypotheses.
   - Compare existing taxonomy extraction against proposed compound-skill additions.
   - Measure incremental coverage improvement.
   - Apply appropriate paired statistical testing.
   Output: Evidence supporting or rejecting taxonomy expansion.
8. Step 8: Final classification and recommendation
   
   Classify every validated candidate into four categories:
   1. New canonical skill required.
   2. Existing canonical skill is sufficient.
   3. Compound phrase maps to multiple existing skills.
   4. Not a meaningful skill.
