(* I_CC_star.v — Causal Consistency Specification (starred = abstract).

   This is the abstract CC spec. A session tracks its own puts p and the
   dependency snapshots G returned by its reads. Each key entry at a replica
   stores the value, its origin <c', t'>, its dependency set d', and the set
   A of puts applied to that key at this replica.

   ===== Translation table (paper notation -> Coq) =====
   Paper                                                    Coq
   --------------------------------------------------------------------------
   T := Nat                                                 Timestamp
   CState := <Set[CTK], Set[Set[CTK]]>                      (list CTK * list (list CTK))
   cInit(c) := <empty, empty>                               ([], [])
   RState := K -> (V × C × T × Set[CTK] × Set[C × T])       Key -> 5-tuple-valued map
   rInit(r, v0) := [k -> <v0, c0, 0, empty, {<c0, 0>}>]     fun _ => (v0, c0, 0, [], [(c0, 0)])
   GetReqPayload := <Set[CTK], Set[Set[CTK]]>               (list CTK * list (list CTK))   -- PAIR
   GetResPayload := Set[CTK]                                list CTK
   PutReqPayload := T × Set[CTK]                            (Timestamp * list CTK)

   Helpers:
     d|k for d : Set[CTK]      = { <c,t,k> | <c,t,k'> in d, k = k' }
     D|k for D : Set[Set[CTK]] = { d|k | d in D }
     applied(ς, <c, t, k>)     = <c, t> in A(ς(k))
     ct(d)                     = { <c, t> | <c, t, k> in d }

   getReq (k)(_, <p, G>) := ret <<p|k, G|k>, <p, G>>
   getGuard (k)(<p, G>)(c, _, ς) :=
       let <_, _, _, d', _> <- ς(k) in
       (forall x in d'. applied(ς, x))
       AND (forall x in p ∪ (⋃ G). applied(ς, x))
   get (k)(_)(_, _, ς) :=
       let <v, c, t, d, _> <- ς(k) in
       let d' := if (c ≠ c0) then d union {<c, t, k>} else empty in
       ret <v, d', ς>
   getRes (_, _)(d')(_, <p, G>) := <p, G union {d'}>
   putReq (k, _)(self, <p, G>) :=
       let t := |p| + 1
       let p' := p union {<self, t, k>}
       ret <<t, p union (UNION G)>, <p', G>>
   putGuard (k, _)(<t, _>)(c, _, ς) :=
       let <_, _, _, d', A> <- ς(k) in
       <c, t, k> NOT-IN d'  AND  <c, t> NOT-IN A
   put (k, v)(<t, d>)(c, _, ς) :=
       let <_, _, _, _, A> <- ς(k) in
       ς[k -> <v, c, t, d, A union {<c, t>} union ct(d|k)>]

   ===== Read guard =====
   A holds the puts on k that this replica has applied, and the puts on k
   that an applied put depends on (covered puts). It starts with the initial
   write <c0, 0>. A put adds itself and its same-key dependencies to A, A
   only grows, and a replica does not apply a put that is already in A.
   Since putReq sends each put with its full dependency set, this keeps the
   stored value at k out of the causal past of every put in A. A read of k is served only when every write it depends on is in
   A of its key at this replica: every dependency of the stored value (on any
   key), and every write at k in the client's p and G. The value returned is
   then not older than anything the client has seen at k. *)

From Coq Require Import List Bool Arith PeanoNat.
Require Import KVS.KVStore.
Export ListNotations.

Module I_CC_star <: AlgDef.

  (* ===== Data types ===== *)

  Definition CTK : Type := (ClientId * Timestamp * Key)%type.

  Definition CState : Type := (list CTK * list (list CTK))%type.

  (* The last component is A, the puts on this key applied here or in the
     causal past of an applied put. *)
  Definition CT : Type := (ClientId * Timestamp)%type.
  Definition REntry : Type := (Val * ClientId * Timestamp * list CTK * list CT)%type.
  Definition RState : Type := Key -> REntry.

  Definition cInit (c : ClientId) : CState := ([], []).

  Definition rInit (r : ReplicaId) (v0 : Val) : RState :=
    fun _k : Key => (v0, c0, 0, @nil CTK, [(c0, 0)]).

  (* GetReqPayload is a PAIR (own-puts-at-k, gets-at-k).
     - first  : list CTK            -- p|k (client's own puts projected to k)
     - second : list (list CTK)     -- G|k (each prior read-snapshot projected to k) *)
  Definition GetReqPayload : Type := (list CTK * list (list CTK))%type.
  Definition GetResPayload : Type := list CTK.
  Definition PutReqPayload : Type := (Timestamp * list CTK)%type.

  (* ===== Decidable equality on payloads ===== *)

  Definition ctk_eq_dec : forall (x y : CTK), {x = y} + {x <> y}.
  Proof. decide equality; try apply Nat.eq_dec; decide equality; apply Nat.eq_dec. Defined.

  Definition GetReqPayload_eq_dec : forall (x y : GetReqPayload), {x = y} + {x <> y}.
  Proof.
    intros [p1 G1] [p2 G2].
    destruct (list_eq_dec ctk_eq_dec p1 p2);
      [destruct (list_eq_dec (list_eq_dec ctk_eq_dec) G1 G2) |];
      try (left; congruence); right; congruence.
  Defined.

  Definition GetResPayload_eq_dec : forall (x y : GetResPayload), {x = y} + {x <> y}.
  Proof. apply list_eq_dec. apply ctk_eq_dec. Defined.

  Definition PutReqPayload_eq_dec : forall (x y : PutReqPayload), {x = y} + {x <> y}.
  Proof.
    intros [t1 d1] [t2 d2].
    destruct (Nat.eq_dec t1 t2);
      [destruct (list_eq_dec ctk_eq_dec d1 d2) |];
      try (left; congruence); right; congruence.
  Defined.

  (* ===== Helpers ===== *)

  (* d|k for d : Set[CTK] = { <c,t,k> in d | k matches }. *)
  Definition proj_dep_to_k (d : list CTK) (k : Key) : list CTK :=
    filter (fun e : CTK => Nat.eqb (snd e) k) d.

  (* D|k for D : Set[Set[CTK]] = { d|k | d in D }. *)
  Definition proj_D_to_k (D : list (list CTK)) (k : Key) : list (list CTK) :=
    map (fun d => proj_dep_to_k d k) D.

  Definition ctk_eqb (x y : CTK) : bool :=
    if ctk_eq_dec x y then true else false.

  Definition mem_ctk (x : CTK) (l : list CTK) : bool :=
    existsb (ctk_eqb x) l.



  (* Big union of a list of dep-sets. *)
  Definition flat_union (D : list (list CTK)) : list CTK :=
    flat_map (fun d => d) D.

  (* applied s <c, t, k>: <c, t> is in A of key k at this replica. *)
  Definition ct_of (x : CTK) : CT := let '(c, t, _) := x in (c, t).

  Definition ct_eqb (x y : CT) : bool :=
    Nat.eqb (fst x) (fst y) && Nat.eqb (snd x) (snd y).

  Definition applied (s : RState) (x : CTK) : bool :=
    let '(c, t, k) := x in
    let '(_, _, _, _, A) := s k in
    existsb (ct_eqb (c, t)) A.

  Definition all_applied (s : RState) (d : list CTK) : bool :=
    forallb (applied s) d.

  (* ===== Operations ===== *)

  (*
       getReq (k)(_, <p, G>) := ret <<p|k, G|k>, <p, G>>
     The payload is a PAIR (p|k, G|k). State unchanged. *)
  Definition getReq (k : Key) (c : ClientId) (sigma : CState)
      : (GetReqPayload * CState) :=
    let '(p, G) := sigma in
    let payload := (proj_dep_to_k p k, proj_D_to_k G k) in
    (payload, sigma).

  (* getGuard (k)(<p, G>)(c, _, ς) :=
       let <_, _, _, d', _> <- ς(k) in
       (forall x in d'. applied(ς, x))
       AND (forall x in p ∪ (⋃ G). applied(ς, x))
     See "Read guard" in the header. *)
  Definition getGuard (k : Key) (payload : GetReqPayload)
      (c : ClientId) (r : ReplicaId) (s : RState) : bool :=
    let '(p_payload, G_payload) := payload in
    let '(_, _, _, d', _) := s k in
    all_applied s d'
    && all_applied s p_payload
    && forallb (all_applied s) G_payload.

  (*
       get (k)(_)(_, _, ς) :=
         let <v, c, t, d, _> <- ς(k) in
         let d' := if (c <> c0) then d union {<c, t, k>} else empty in
         ret <v, d', ς>
     Reads of the initial value (writer c0) return an empty payload, so
     <c0, 0, k> never enters a client's G. *)
  Definition get (k : Key) (p : GetReqPayload) (c : ClientId) (r : ReplicaId)
      (s : RState) : (Val * GetResPayload * RState) :=
    let '(v, c_origin, t, d, _) := s k in
    let d' := if Nat.eq_dec c_origin c0
              then [] : list CTK
              else (c_origin, t, k) :: d in
    (v, d', s).

  (*
       getRes (_, _)(d')(_, <p, G>) := <p, G union {d'}> *)
  Definition getRes (k : Key) (v : Val) (d' : GetResPayload) (c : ClientId)
      (sigma : CState) : CState :=
    let '(p, G) := sigma in
    (p, d' :: G).

  (*
       putReq (k, _)(self, <p, G>) :=
         let t := |p| + 1
         let p' := p union {<self, t, k>}
         ret <<t, p union (UNION G)>, <p', G>> *)
  Definition putReq (k : Key) (v : Val) (self : ClientId) (sigma : CState)
      : (PutReqPayload * CState) :=
    let '(p, G) := sigma in
    let t := length p + 1 in
    let p' := (self, t, k) :: p in
    let payload_deps := p ++ flat_union G in
    ((t, payload_deps), (p', G)).

  (*
       putGuard (k, _)(<t, _>)(c, _, ς) :=
         let <_, _, _, d', A> <- ς(k) in
         <c, t, k> NOT-IN d'  AND  <c, t> NOT-IN A *)
  Definition putGuard (k : Key) (v : Val) (payload : PutReqPayload) (c : ClientId)
      (r : ReplicaId) (s : RState) : bool :=
    let '(t, _) := payload in
    let '(_, _, _, d', A) := s k in
    negb (mem_ctk (c, t, k) d')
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

End I_CC_star.
