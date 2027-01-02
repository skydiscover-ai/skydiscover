(* I_LCC_star.v — Labeled Causal Consistency Specification (starred = abstract).

   ===== Design =====

   LCC is causal consistency, but per topic. Every put is tagged with a label
   (think Kafka topic, Slack channel, pub/sub subject). Every client declares
   which labels it cares about. Causal delivery for a client is enforced only
   for labels the client is interested in.

   Compared with I_CC_star, three differences:
     (a) Dependency entries are quadruples (c, t, k, l) instead of triples (c, t, k).
     (b) The spec is parameterized by `lab : Val -> Label` (label of each value)
         and `clientLabs : ClientId -> list Label` (each client's relevant labels).
     (c) getReq and getGuard filter by the requesting client's label set L:
         the payload is `p|k|L` and `G|k|L`, and getGuard checks the stored
         value's dependencies in L.

   ===== Translation table (paper notation -> Coq) =====
   Paper                                              Coq
   ----------------------------------------------------------------------
   L                                                  Label = nat
   lab : V -> L                                       Parameter lab : Val -> Label
   clientLabs : C -> Set[L]                           Parameter clientLabs : ClientId -> list Label
   T := Nat                                           Timestamp = nat
   CState := <Set[CxTxKxL], Set[Set[CxTxKxL]]>        (list CTKL * list (list CTKL))
   cInit(c) := <empty, empty>                         ([], [])
   RState := K -> (V x C x T x Set[CxTxKxL] x Set[CxT])   Key -> REntry
   rInit(r, v0) := [k -> <v0, c0, 0, empty, {<c0, 0>}>]  fun _k => (v0, c0, 0, [], [(c0, 0)])
   GetReqPayload := <Set[CxTxKxL], Set[Set[CxTxKxL]]> (list CTKL * list (list CTKL))
   GetResPayload := Set[CxTxKxL]                      list CTKL
   PutReqPayload := T x Set[CxTxKxL]                  (Timestamp * list CTKL)

   getReq (k)(_, <p, G>) :=
       let L := clientLabs(self) in
       ret <<p|k|L, G|k|L>, <p, G>>
   getGuard (k)(<p, G>)(c, _, ς) :=
       let <_, _, _, d', _> <- ς(k) in
       let L := clientLabs(c) in
       (forall x in d'|L. applied(ς, x))
       AND (forall x in p ∪ (⋃ G). applied(ς, x))
   get (k)(_)(_, _, ς) :=
       let <v, c, t, d, _> <- ς(k) in
       let d' := if (c <> c0) then d union {<c, t, k, lab(v)>} else empty in
       ret <v, d', ς>
   getRes (_, _)(d')(_, <p, G>) := <p, G union {d'}>
   putReq (k, v)(self, <p, G>) :=
       let t := |p| + 1
       let p' := p union {<self, t, k, lab(v)>}
       ret <<t, p union (UNION G)>, <p', G>>
   putGuard (k, v)(<t, _>)(c, _, ς) :=
       let <_, _, _, d', A> <- ς(k) in
       <c, t, k, lab(v)> NOT-IN d'  AND  <c, t> NOT-IN A
   put (k, v)(<t, d>)(c, _, ς) :=
       let <_, _, _, _, A> <- ς(k) in
       ς[k -> <v, c, t, d, A union {<c, t>} union ct(d|k)>]

   d|k = {<c, t, k, l> | <c, t, k', l> in d AND k = k'}
   D|k = {d|k | d in D}
   d|L = {<c, t, k, l> | <c, t, k, l> in d AND l in L}
   D|L = {d|L | d in D}
   applied(ς, <c, t, k, _>) = <c, t> in A(ς(k))
   ct(d) = {<c, t> | <c, t, k, l> in d}

   ===== Read guard =====
   A holds the puts on k that this replica has applied, and the puts on k
   that an applied put depends on (covered puts). It starts with the initial
   write <c0, 0>. A put adds itself and its same-key dependencies to A, A
   only grows, and a replica does not apply a put that is already in A.
   Since putReq sends each put with its full dependency set, this keeps the
   stored value at k out of the causal past of every put in A. A read of k by a client with label set L is served only when
   every write it depends on that carries a label in L is in A of its key at
   this replica: the stored value's dependencies in L, and the client's p and
   G at k (already filtered to L by getReq).
 *)

From Coq Require Import List Bool Arith PeanoNat.
Require Import KVS.KVStore.
Export ListNotations.

(* ===== Spec parameters =====

   `lab` and `clientLabs` are parameters of the LCC spec (analogous to KVStore's
   `c0`, `allClients`, `allReplicas`). Any concrete instantiation provides them. *)

Definition Label : Type := nat.

Parameter lab : Val -> Label.
Parameter clientLabs : ClientId -> list Label.

Module I_LCC_star <: AlgDef.

  (* ===== Data types ===== *)

  Definition CTKL : Type := (ClientId * Timestamp * Key * Label)%type.

  Definition CState : Type := (list CTKL * list (list CTKL))%type.

  (* The last component is A, the puts on this key applied here or in the
     causal past of an applied put. *)
  Definition CT : Type := (ClientId * Timestamp)%type.
  Definition REntry : Type := (Val * ClientId * Timestamp * list CTKL * list CT)%type.
  Definition RState : Type := Key -> REntry.

  Definition cInit (c : ClientId) : CState := ([], []).

  Definition rInit (r : ReplicaId) (v0 : Val) : RState :=
    fun _k : Key => (v0, c0, 0, @nil CTKL, [(c0, 0)]).

  (* GetReqPayload mirrors I_CC_star's pair shape, but with CTKL quadruples
     and label-filtered projections. *)
  Definition GetReqPayload : Type := (list CTKL * list (list CTKL))%type.
  Definition GetResPayload : Type := list CTKL.
  Definition PutReqPayload : Type := (Timestamp * list CTKL)%type.

  (* ===== Decidable equality on payloads ===== *)

  Definition ctkl_eq_dec : forall (x y : CTKL), {x = y} + {x <> y}.
  Proof.
    intros [[[c1 t1] k1] l1] [[[c2 t2] k2] l2].
    destruct (Nat.eq_dec c1 c2);
      [destruct (Nat.eq_dec t1 t2);
       [destruct (Nat.eq_dec k1 k2);
        [destruct (Nat.eq_dec l1 l2) |] |] |];
      try (left; congruence); right; congruence.
  Defined.

  Definition GetReqPayload_eq_dec : forall (x y : GetReqPayload), {x = y} + {x <> y}.
  Proof.
    intros [p1 G1] [p2 G2].
    destruct (list_eq_dec ctkl_eq_dec p1 p2);
      [destruct (list_eq_dec (list_eq_dec ctkl_eq_dec) G1 G2) |];
      try (left; congruence); right; congruence.
  Defined.

  Definition GetResPayload_eq_dec : forall (x y : GetResPayload), {x = y} + {x <> y}.
  Proof. apply list_eq_dec. apply ctkl_eq_dec. Defined.

  Definition PutReqPayload_eq_dec : forall (x y : PutReqPayload), {x = y} + {x <> y}.
  Proof.
    intros [t1 d1] [t2 d2].
    destruct (Nat.eq_dec t1 t2);
      [destruct (list_eq_dec ctkl_eq_dec d1 d2) |];
      try (left; congruence); right; congruence.
  Defined.

  (* ===== Projections =====

     Field accessors for CTKL = (((c, t), k), l). *)
  Definition ctkl_client (e : CTKL) : ClientId := fst (fst (fst e)).
  Definition ctkl_ts (e : CTKL) : Timestamp := snd (fst (fst e)).
  Definition ctkl_key (e : CTKL) : Key := snd (fst e).
  Definition ctkl_label (e : CTKL) : Label := snd e.

  (* d|k = {<c,t,k,l> in d | k matches}. *)
  Definition proj_dep_to_k (d : list CTKL) (k : Key) : list CTKL :=
    filter (fun e : CTKL => Nat.eqb (ctkl_key e) k) d.

  (* D|k = {d|k | d in D}. *)
  Definition proj_D_to_k (D : list (list CTKL)) (k : Key) : list (list CTKL) :=
    map (fun d => proj_dep_to_k d k) D.

  (* Membership of a label in a label set. *)
  Definition mem_label (l : Label) (L : list Label) : bool :=
    existsb (Nat.eqb l) L.

  (* d|L = {<c,t,k,l> in d | l in L}. *)
  Definition proj_dep_to_L (d : list CTKL) (L : list Label) : list CTKL :=
    filter (fun e : CTKL => mem_label (ctkl_label e) L) d.

  (* D|L = {d|L | d in D}. *)
  Definition proj_D_to_L (D : list (list CTKL)) (L : list Label) : list (list CTKL) :=
    map (fun d => proj_dep_to_L d L) D.

  (* ===== Equality and membership over CTKL ===== *)

  Definition ctkl_eqb (x y : CTKL) : bool :=
    if ctkl_eq_dec x y then true else false.

  Definition mem_ctkl (x : CTKL) (l : list CTKL) : bool :=
    existsb (ctkl_eqb x) l.

  (* Big union of a list of dep-sets. *)
  Definition flat_union (D : list (list CTKL)) : list CTKL :=
    flat_map (fun d => d) D.

  (* applied s <c, t, k, _>: <c, t> is in A of key k at this replica. *)
  Definition ct_of (x : CTKL) : CT := let '(c, t, _, _) := x in (c, t).

  Definition ct_eqb (x y : CT) : bool :=
    Nat.eqb (fst x) (fst y) && Nat.eqb (snd x) (snd y).

  Definition applied (s : RState) (x : CTKL) : bool :=
    let '(c, t, k, _) := x in
    let '(_, _, _, _, A) := s k in
    existsb (ct_eqb (c, t)) A.

  Definition all_applied (s : RState) (d : list CTKL) : bool :=
    forallb (applied s) d.

  (* ===== Operations ===== *)

  (*
       getReq (k)(_, <p, G>) :=
         let L := clientLabs(self) in
         ret <<p|k|L, G|k|L>, <p, G>>
     The payload is the label-filtered projection at k of both p and G. *)
  Definition getReq (k : Key) (c : ClientId) (sigma : CState)
      : (GetReqPayload * CState) :=
    let '(p, G) := sigma in
    let L := clientLabs c in
    let payload :=
      (proj_dep_to_L (proj_dep_to_k p k) L,
       proj_D_to_L (proj_D_to_k G k) L) in
    (payload, sigma).

  (* getGuard (k)(<p, G>)(c, _, ς) :=
       let <_, _, _, d', _> <- ς(k) in
       let L := clientLabs(c) in
       (forall x in d'|L. applied(ς, x))
       AND (forall x in p ∪ (⋃ G). applied(ς, x))
     See "Read guard" in the header. *)
  Definition getGuard (k : Key) (payload : GetReqPayload)
      (c : ClientId) (r : ReplicaId) (s : RState) : bool :=
    let '(p_payload, G_payload) := payload in
    let '(_, _, _, d', _) := s k in
    let L := clientLabs c in
    all_applied s (proj_dep_to_L d' L)
    && all_applied s p_payload
    && forallb (all_applied s) G_payload.

  (* Reads of the initial value return an empty payload:
       get (k)(_)(_, _, ς) :=
         let <v, c, t, d, _> <- ς(k) in
         let d' := if (c <> c0) then d union {<c, t, k, lab(v)>} else empty in
         ret <v, d', ς> *)
  Definition get (k : Key) (p : GetReqPayload) (c : ClientId) (r : ReplicaId)
      (s : RState) : (Val * GetResPayload * RState) :=
    let '(v, c_origin, t, d, _) := s k in
    let d' := if Nat.eq_dec c_origin c0
              then [] : list CTKL
              else (c_origin, t, k, lab v) :: d in
    (v, d', s).

  (*
       getRes (_, _)(d')(_, <p, G>) := <p, G union {d'}> *)
  Definition getRes (k : Key) (v : Val) (d' : GetResPayload) (c : ClientId)
      (sigma : CState) : CState :=
    let '(p, G) := sigma in
    (p, d' :: G).

  (*
       putReq (k, v)(self, <p, G>) :=
         let t := |p| + 1
         let p' := p union {<self, t, k, lab(v)>}
         ret <<t, p union (UNION G)>, <p', G>> *)
  Definition putReq (k : Key) (v : Val) (self : ClientId) (sigma : CState)
      : (PutReqPayload * CState) :=
    let '(p, G) := sigma in
    let t := length p + 1 in
    let p' := (self, t, k, lab v) :: p in
    let payload_deps := p ++ flat_union G in
    ((t, payload_deps), (p', G)).

  (*
       putGuard (k, v)(<t, _>)(c, _, ς) :=
         let <_, _, _, d', A> <- ς(k) in
         <c, t, k, lab(v)> NOT-IN d'  AND  <c, t> NOT-IN A *)
  Definition putGuard (k : Key) (v : Val) (payload : PutReqPayload) (c : ClientId)
      (r : ReplicaId) (s : RState) : bool :=
    let '(t, _) := payload in
    let '(_, _, _, d', A) := s k in
    negb (mem_ctkl (c, t, k, lab v) d')
    && negb (existsb (ct_eqb (c, t)) A).

  (*
       put (k, v)(<t, d>)(c, _, ς) :=
         let <_, _, _, _, A> <- ς(k) in
         ς[k -> <v, c, t, d, A union {<c, t>} union ct(d|k)>] *)
  Definition put (k : Key) (v : Val) (payload : PutReqPayload) (c : ClientId)
      (r : ReplicaId) (s : RState) : RState :=
    let '(t, d) := payload in
    let '(_, _, _, _, A) := s k in
    fun k' : Key =>
      if Nat.eq_dec k k'
      then (v, c, t, d, (c, t) :: map ct_of (proj_dep_to_k d k) ++ A)
      else s k'.

End I_LCC_star.
