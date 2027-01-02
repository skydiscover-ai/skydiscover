(* I_RYW_star.v — Read Your Writes Specification (starred = abstract).

   This is the abstract RYW spec. Concrete RYW implementations refine it.
   It tracks every put a client has done as a set, and the read-guard
   requires that the read replica has applied every one of the requesting
   client's own past puts on the key.

   ===== Translation table (paper notation -> Coq) =====
   Paper                                                Coq
   --------------------------------------------------------------------
   T := Nat                                             Timestamp (= nat, in framework)
   CState := Set[K x T]                                 list (Timestamp * Key)
                                                        (see note below)
   cInit(c) := empty-set                                []
   RState := K |-> (V x C x T x Set[T] x Set[C x T])    Key -> (Val * ClientId * Timestamp * list Timestamp
                                                                * list (ClientId * Timestamp))
   rInit(r, v0) := [k |-> <v0, c0, 0, empty, empty>]    fun _ => (v0, c0, 0, [], [])
   GetReqPayload := Set[T]                              list Timestamp
   GetResPayload := Unit                                unit
   PutReqPayload := T x Set[T]                          (Timestamp * list Timestamp)
   p|_k := { t | <t,k> in p }                           p_at_k via filter + map
   A|_c := { t | <c,t> in A }                           applied_by via filter + map

   getReq (k)(_, p) := ret <p|_k, p>
   getGuard (k)(p)(c, _, sigma) :=
       let <_, c', t', p', A> <- sigma(k) in
       p subset A|_c  /\  (c = c' ==> p subset (p' union {t'}))
   get (k)(_)(_,_, sigma) :=
       let <v, _, _, _, _> <- sigma(k) in ret <v, unit, sigma>
   getRes (_,_)(_)(_, p) := ret p
   putReq (k,_)(_, p) :=
       let t := |p| + 1, p' := p union {<t, k>} in
       ret <<t, p|_k>, p'>
   putGuard always true
   put (k, v)(<t, p>)(c, _, sigma) :=
       let <_, _, _, _, A> <- sigma(k) in
       sigma[k |-> <v, c, t, p, A union {<c, t>}>]

   ===== Read guard =====
   Each key entry stores the current value, its origin <c', t'>, the
   timestamps p' of the origin client's earlier puts on k, and the set A of
   puts applied to k at this replica. Replicas may apply puts in any order,
   so a read of k by client c is served only when both hold:
     (1) the replica has applied every past put of c on k   (p subset A|_c);
     (2) if the stored value is c's own, it is not older than any of c's
         puts on k                          (c = c' ==> p subset (p' union {t'})).

   ===== Note on pair order =====
   Session elements are ordered (Timestamp, Key), as in putReq (which adds
   <t, k>) and in p|_k := { t | <t, k> in p }. *)

From Coq Require Import List Bool Arith PeanoNat.
Require Import KVS.KVStore.
Export ListNotations.

Module I_RYW_star <: AlgDef.

  (* ===== Data types ===== *)

  (* CState : list (Timestamp * Key). See header note on ordering. *)
  Definition CState : Type := list (Timestamp * Key).

  (* RState : Key -> (Val * ClientId * Timestamp * list Timestamp
                      * list (ClientId * Timestamp)).
     For each key k, the entry stores (value, origin client, origin timestamp,
     timestamps of past puts on key k, puts applied to key k). *)
  Definition RState : Type :=
    Key -> (Val * ClientId * Timestamp * list Timestamp * list (ClientId * Timestamp)).

  (* cInit(c) := empty-set *)
  Definition cInit (c : ClientId) : CState := [].

  (* rInit(r, v0) := [k |-> <v0, c0, 0, empty, empty>] *)
  Definition rInit (r : ReplicaId) (v0 : Val) : RState :=
    fun _k : Key => (v0, c0, 0, @nil Timestamp, @nil (ClientId * Timestamp)).

  Definition GetReqPayload : Type := list Timestamp.
  Definition GetResPayload : Type := unit.
  Definition PutReqPayload : Type := (Timestamp * list Timestamp)%type.

  (* ===== Decidable equality on payloads (required by AlgDef) ===== *)

  Definition GetReqPayload_eq_dec : forall (x y : GetReqPayload), {x = y} + {x <> y}.
  Proof. apply list_eq_dec. apply Nat.eq_dec. Defined.

  Definition GetResPayload_eq_dec : forall (x y : GetResPayload), {x = y} + {x <> y}.
  Proof. decide equality. Defined.

  Definition PutReqPayload_eq_dec : forall (x y : PutReqPayload), {x = y} + {x <> y}.
  Proof.
    intros [t1 p1] [t2 p2].
    destruct (Nat.eq_dec t1 t2);
      [destruct (list_eq_dec Nat.eq_dec p1 p2) |];
      try (left; congruence); right; congruence.
  Defined.

  (* ===== Helpers from the figure ===== *)

  (* p|_k := { t | <t, k> in p }.
     Returns the timestamps in p whose paired key is k. *)
  Definition p_at_k (p : CState) (k : Key) : list Timestamp :=
    map fst (filter (fun e : Timestamp * Key => Nat.eqb (snd e) k) p).

  (* A|_c := {t | <c, t> in A}: the timestamps of c's puts in the applied set A. *)
  Definition applied_by (A : list (ClientId * Timestamp)) (c : ClientId)
      : list Timestamp :=
    map snd (filter (fun e : ClientId * Timestamp => Nat.eqb (fst e) c) A).

  (* p subset q (over list Timestamp), used in the getGuard. *)
  Definition list_subset (p q : list Timestamp) : bool :=
    forallb (fun x => existsb (Nat.eqb x) q) p.

  (* ===== Operations ===== *)

  (*
       getReq (k) (_, p) := ret <p|_k, p> *)
  Definition getReq (k : Key) (c : ClientId) (sigma : CState)
      : (GetReqPayload * CState) :=
    (p_at_k sigma k, sigma).

  (* getGuard (k)(p)(c, _, sigma) :=
       let <_, c', t', p', A> <- sigma(k) in
       p subset A|_c  /\  (c = c' ==> p subset (p' union {t'}))
     (1) the replica has applied all of c's past puts on k;
     (2) a stored value of c's own is not older than any of them. *)
  Definition getGuard (k : Key) (p : GetReqPayload) (c : ClientId) (r : ReplicaId)
      (s : RState) : bool :=
    let '(_, c', t', p', A) := s k in
    list_subset p (applied_by A c)
    && (if Nat.eq_dec c c'
        then list_subset p (t' :: p')
        else true).

  (*
       get (k)(_)(_,_, sigma) := let <v, _, _, _, _> <- sigma(k) in ret <v, unit, sigma> *)
  Definition get (k : Key) (p : GetReqPayload) (c : ClientId) (r : ReplicaId)
      (s : RState) : (Val * GetResPayload * RState) :=
    let '(v, _, _, _, _) := s k in (v, tt, s).

  (*
       getRes (_, _)(_)(_, p) := ret p
     Returns session state unchanged. *)
  Definition getRes (k : Key) (v : Val) (p : GetResPayload) (c : ClientId)
      (sigma : CState) : CState :=
    sigma.

  (*
       putReq (k, _)(_, p) :=
         let t := |p| + 1
         let p' := p union {<t, k>}
         ret <<t, p|_k>, p'> *)
  Definition putReq (k : Key) (v : Val) (c : ClientId) (sigma : CState)
      : (PutReqPayload * CState) :=
    let t := length sigma + 1 in
    let sigma' := (t, k) :: sigma in
    ((t, p_at_k sigma k), sigma').

  (* putGuard always true. *)
  Definition putGuard (k : Key) (v : Val) (p : PutReqPayload) (c : ClientId)
      (r : ReplicaId) (s : RState) : bool :=
    true.

  (*
       put (k, v)(<t, p>)(c, _, sigma) :=
         let <_, _, _, _, A> <- sigma(k) in
         sigma[k |-> <v, c, t, p, A union {<c, t>}>] *)
  Definition put (k : Key) (v : Val) (p : PutReqPayload) (c : ClientId)
      (r : ReplicaId) (s : RState) : RState :=
    let '(t, past) := p in
    let '(_, _, _, _, A) := s k in
    fun k' : Key => if Nat.eq_dec k k' then (v, c, t, past, (c, t) :: A) else s k'.

End I_RYW_star.
