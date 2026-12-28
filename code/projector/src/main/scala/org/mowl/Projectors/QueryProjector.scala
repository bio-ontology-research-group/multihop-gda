package org.mowl.Projectors

import org.semanticweb.owlapi.model._
import org.semanticweb.owlapi.model.parameters.Imports
import scala.collection.JavaConverters._
import scala.collection.mutable

sealed trait QueryProjectorExpression {
  def getOperator: String
  def getKey: String
  def getPattern: String
  def getIRI: String = ""
  def getChildren: java.util.List[QueryProjectorExpression] =
    java.util.Collections.emptyList[QueryProjectorExpression]()
}

final case class QueryProjectorAnchor(iri: String) extends QueryProjectorExpression {
  override def getOperator = "Anchor"
  override def getIRI = iri
  override def getKey = "A" + iri.length + ":" + iri
  override def getPattern = "Anchor"
}

final case class QueryProjectorProjection(role: String, child: QueryProjectorExpression)
    extends QueryProjectorExpression {
  override def getOperator = "P"
  override def getIRI = role
  override def getChildren = java.util.Collections.singletonList(child)
  override def getKey = "P" + role.length + ":" + role + child.getKey
  override def getPattern = "P(" + child.getPattern + ")"
}

final case class QueryProjectorIntersection(children: Vector[QueryProjectorExpression])
    extends QueryProjectorExpression {
  override def getOperator = "I"
  override def getChildren = new java.util.ArrayList[QueryProjectorExpression](children.asJava)
  override def getKey = "I" + children.size + ":" + children.map(_.getKey).mkString
  override def getPattern = "I(" + children.map(_.getPattern).sorted.mkString(",") + ")"
}

final class QueryProjectorProvenance(
    val ontologyID: String, val ontologyIRI: String, val documentIRI: String, val axiom: String,
    val answerIRI: String, val original: QueryProjectorExpression, val taxonomy: Boolean) {
  def getOntologyID = ontologyID
  def getOntologyIRI = ontologyIRI
  def getDocumentIRI = documentIRI
  def getAxiom = axiom
  def getAnswerIRI = answerIRI
  def getOriginalExpression = original
  def isTopLevelTaxonomy = taxonomy
}

final class QueryProjectorGroup(
    val query: QueryProjectorExpression, val answers: Vector[String],
    val provenance: Vector[QueryProjectorProvenance]) {
  def getQuery = query
  def getKey = query.getKey
  def getPattern = query.getPattern
  def getAssertedAnswers = new java.util.ArrayList[String](answers.asJava)
  def getProvenance = new java.util.ArrayList[QueryProjectorProvenance](provenance.asJava)
}

final class QueryProjectorPattern(
    val pattern: String, val queries: Long, val answers: Long, val occurrences: Long) {
  def getPattern = pattern
  def getUniqueQueryCount = queries
  def getAssertedQueryAnswerCount = answers
  def getAxiomOccurrenceCount = occurrences
}

final class QueryProjectorResult(
    val groups: Vector[QueryProjectorGroup], val inventory: Vector[QueryProjectorPattern],
    val counts: Map[String, Long], val importsIncluded: Boolean,
    val declarations: Vector[String]) {
  def getGroups = new java.util.ArrayList[QueryProjectorGroup](groups.asJava)
  def getPatternInventory = new java.util.ArrayList[QueryProjectorPattern](inventory.asJava)
  def getCounts: java.util.Map[String, java.lang.Long] = {
    val result = new java.util.LinkedHashMap[String, java.lang.Long]()
    counts.toSeq.sortBy(_._1).foreach { case (name, count) => result.put(name, java.lang.Long.valueOf(count)) }
    result
  }
  def isImportsIncluded = importsIncluded
  def getDeclaredImports = new java.util.ArrayList[String](declarations.asJava)
  def getFragment = "conjunctive-existential Anchor/P/I; union unsupported; no reasoner"
  def getAnswerSemantics = "All collected asserted named-class answers, not complete entailment"
  def getProjectionSemantics = "P(r,B) is ontology preimage; graph traversal from B uses inverse r"
  def getTaxonomyRole = "http://subclassof"
}

/** Compile asserted ontology class expressions into grouped recursive queries, not graph triples. */
final class QueryProjector {
  private val taxonomyRole = "http://subclassof"

  private def parse(expression: OWLClassExpression): QueryProjectorExpression = expression match {
    case named: OWLClass => QueryProjectorAnchor(named.getIRI.toString)
    case some: OWLObjectSomeValuesFrom =>
      if (some.getProperty.isAnonymous) throw new IllegalArgumentException("inverse_or_anonymous_role")
      QueryProjectorProjection(some.getProperty.asOWLObjectProperty.getIRI.toString, parse(some.getFiller))
    case intersection: OWLObjectIntersectionOf =>
      QueryProjectorIntersection(intersection.getOperands.asScala.toVector.map(parse))
    case other => throw new IllegalArgumentException("unsupported_expression:" + other.getClassExpressionType.getName)
  }

  private def canonical(expression: QueryProjectorExpression): QueryProjectorExpression = expression match {
    case anchor: QueryProjectorAnchor => anchor
    case QueryProjectorProjection(role, child) => QueryProjectorProjection(role, canonical(child))
    case QueryProjectorIntersection(children) =>
      val flattened = children.map(canonical).flatMap {
        case QueryProjectorIntersection(nested) => nested
        case other => Vector(other)
      }
      val unique = flattened.groupBy(_.getKey).toSeq.sortBy(_._1).map(_._2.head).toVector
      if (unique.isEmpty) throw new IllegalArgumentException("empty_intersection")
      if (unique.size == 1) unique.head else QueryProjectorIntersection(unique)
  }

  /** Prefix inclusion matches any entity in the full axiom signature; exclusion vetoes any match. */
  def project(ontology: OWLOntology, importsPolicy: Imports,
      includeSignaturePrefixes: java.util.List[String],
      excludeSignaturePrefixes: java.util.List[String]): QueryProjectorResult = {
    require(ontology != null && importsPolicy != null, "Ontology and explicit imports policy are required")
    require(includeSignaturePrefixes != null && excludeSignaturePrefixes != null, "Prefix lists must be explicit")
    val include = includeSignaturePrefixes.asScala.toVector
    val exclude = excludeSignaturePrefixes.asScala.toVector
    val owners = (if (importsPolicy == Imports.INCLUDED) ontology.getImportsClosure.asScala.toVector else Vector(ontology))
      .sortBy { o =>
        val iri = if (o.getOntologyID.getOntologyIRI.isPresent) o.getOntologyID.getOntologyIRI.get.toString else ""
        (o.getOWLOntologyManager.getOntologyDocumentIRI(o).toString, iri)
      }
    val counts = mutable.Map[String, Long]().withDefaultValue(0L)
    val collected = mutable.Map[String, (QueryProjectorExpression, mutable.Set[String], mutable.ArrayBuffer[QueryProjectorProvenance])]()
    def count(name: String): Unit = { counts(name) += 1L }
    owners.foreach { owner =>
      val origin = owner.getOntologyID.toString
      val ontologyIRI = if (owner.getOntologyID.getOntologyIRI.isPresent) owner.getOntologyID.getOntologyIRI.get.toString else ""
      val document = owner.getOWLOntologyManager.getOntologyDocumentIRI(owner).toString
      owner.getAxioms().asScala.toVector.sortBy(_.toString).foreach { axiom =>
        count("axioms_seen")
        val signature = axiom.getSignature.asScala.toVector.map(_.getIRI.toString)
        if (exclude.exists(prefix => signature.exists(_.startsWith(prefix)))) count("excluded_signature_prefix")
        else if (include.nonEmpty && !include.exists(prefix => signature.exists(_.startsWith(prefix)))) count("not_included_signature_prefix")
        else {
          def add(answer: OWLClass, body: OWLClassExpression): Unit = {
            try {
              val original = parse(body)
              val canonicalBody = canonical(original)
              val taxonomy = canonicalBody.isInstanceOf[QueryProjectorAnchor]
              val normalized = if (taxonomy) QueryProjectorProjection(taxonomyRole, canonicalBody) else canonicalBody
              val entry = collected.getOrElseUpdate(normalized.getKey,
                (normalized, mutable.Set[String](), mutable.ArrayBuffer[QueryProjectorProvenance]()))
              entry._2 += answer.getIRI.toString
              entry._3 += new QueryProjectorProvenance(origin, ontologyIRI, document, axiom.toString,
                answer.getIRI.toString, original, taxonomy)
              count("collected_axiom_answer_occurrences")
            } catch {
              case error: IllegalArgumentException => count("skipped:" + error.getMessage)
            }
          }
          axiom match {
            case sub: OWLSubClassOfAxiom =>
              if (sub.getSubClass.isAnonymous) count("skipped:anonymous_subclass_left")
              else add(sub.getSubClass.asOWLClass, sub.getSuperClass)
            case equivalence: OWLEquivalentClassesAxiom =>
              val expressions = equivalence.getClassExpressions.asScala.toVector.sortBy(_.toString)
              val answers = expressions.collect { case named: OWLClass => named }
              if (answers.isEmpty) count("skipped:equivalence_without_named_answer")
              answers.foreach(answer => expressions.filterNot(_ == answer).foreach(body => add(answer, body)))
            case _ => count("skipped:axiom_type:" + axiom.getAxiomType.getName)
          }
        }
      }
    }
    val groups = collected.toSeq.sortBy(_._1).map { case (_, (query, answers, provenance)) =>
      new QueryProjectorGroup(query, answers.toVector.sorted, provenance.toVector)
    }.toVector
    val inventory = groups.groupBy(_.getPattern).toSeq.sortBy(_._1).map { case (pattern, entries) =>
      new QueryProjectorPattern(pattern, entries.size.toLong,
        entries.map(_.answers.size.toLong).sum, entries.map(_.provenance.size.toLong).sum)
    }.toVector
    counts("unique_queries") = groups.size.toLong
    val declarations = owners.flatMap(_.getImportsDeclarations.asScala.map(_.getIRI.toString)).distinct.sorted
    new QueryProjectorResult(groups, inventory, counts.toMap, importsPolicy == Imports.INCLUDED, declarations)
  }
}
